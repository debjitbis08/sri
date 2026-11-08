# Relation operator space v1: results

Run 2026-11-09 under the [frozen contract](relation-operator-space-v1.md) (SHA-256
`bdb064580d54846aea2a16f377ff4d45ed7366ce714729c4a0de9fcd23a7bd39`), revision `2e2b7d7`, clean tree.
All 68 fits completed (17 arms × seeds 450–453), plus 3 learning-rate selection fits. Final checkpoints only,
no tuning beyond the declared selection. Means over seeds; seed ranges are descriptive, not confidence
intervals. Reports: `reports/relation-operator-space-v1{.json.gz,-summary.json,-runtime.json}`.

## What happened

**No arm passes. Composing operators inside the code space fails; composing at the entity level is exact.**

- **Edges fit.** Every arm except whitening meets the fit precondition: structured training-edge F1 1.00 and
  empty-query rejection 1.00. `likes` (arbitrary) also fits at d = 32 under edge training.
- **Edge-only training gives no latent composition.** Held-out length-2 F1 is 0.04–0.09 in every bilinear arm.
  Even the *trained* length-2 types score 0.04–0.11 under edge training.
- **Path training fits what it was trained on and little else.** Trained length-2 types reach F1 1.00. Held-out
  length-2 types reach 0.16–0.29, and lengths 3–4 reach 0.08–0.27, including the stratum built only from
  trained pairs. This is reuse of the trained pairs, not a composable step.
- **The unit-norm arm ranks but does not threshold.** Its held-out length-2 *average precision* is 0.90
  (edge) and 0.97 (path), against 0.29–0.76 elsewhere. F1 stays at 0.09 and 0.47, because predicted sets hold 31–85 (edge) and 2–46 (path) of the
  86 candidates where the oracle set has 1–6 members. Most of the latent failure is calibration,
  not ranking, in this arm only.
- **The entity-set readout composes exactly whenever edges fit.** It reaches 1.00 F1 on held-out types at every
  length, with full empty rejection, order and identity, for every arm meeting the precondition. That includes
  the MLP control, which has no operators at all.

Under the contract's decision table this is the "only the entity-set readout composes" outcome. On this
fixture the operator space gives no advantage over the current MLP reader.

## Fit and composition

Structured relations. Latent unless marked; "set" is the entity-set diagnostic readout. Mean over 4 seeds.

| Arm | Edge F1 | Trained L2 | Held-out L2 | Held-out L2 AP | L3 trained-adj | L3 novel | L4 novel | Set, held-out L2 / L4 |
|---|---|---|---|---|---|---|---|---|
| bank-plain K4 d32, edge | 1.00 | 0.04 | 0.05 | 0.29 | 0.05 | 0.09 | 0.09 | 1.00 / 1.00 |
| bank-plain K4 d32, path | 1.00 | 1.00 | 0.25 | 0.69 | 0.11 | 0.11 | 0.13 | 1.00 / 1.00 |
| bank-unit K4 d32, edge | 1.00 | 0.11 | 0.09 | 0.90 | 0.27 | 0.24 | 0.11 | 1.00 / 1.00 |
| bank-unit K4 d32, path | 1.00 | 1.00 | 0.47 | 0.97 | 0.61 | 0.30 | 0.25 | 1.00 / 1.00 |
| bank-whiten K4 d32, edge | 0.48 | 0.03 | 0.03 | 0.11 | 0.02 | 0.03 | 0.05 | 0.39 / 0.35 |
| bank-whiten K4 d32, path | 0.17 | 0.93 | 0.24 | 0.51 | 0.02 | 0.02 | 0.02 | 0.07 / 0.03 |
| bank-block K4 d32, edge | 1.00 | 0.05 | 0.04 | 0.56 | 0.13 | 0.21 | 0.06 | 1.00 / 1.00 |
| bank-block K4 d32, path | 0.91 | 1.00 | 0.28 | 0.61 | 0.16 | 0.13 | 0.11 | 0.81 / 0.82 |
| bank-plain K8 d32, edge | 1.00 | 0.05 | 0.05 | 0.35 | 0.07 | 0.04 | 0.06 | 1.00 / 1.00 |
| bank-plain K8 d32, path | 1.00 | 1.00 | 0.21 | 0.73 | 0.12 | 0.10 | 0.16 | 1.00 / 1.00 |
| bank-plain K4 d16, edge | 1.00 | 0.05 | 0.04 | 0.37 | 0.03 | 0.05 | 0.06 | 0.99 / 1.00 |
| bank-plain K4 d16, path | 0.69 | 0.98 | 0.16 | 0.55 | 0.12 | 0.08 | 0.13 | 0.72 / 0.75 |
| bank-plain K8 d16, edge | 1.00 | 0.05 | 0.04 | 0.24 | 0.06 | 0.09 | 0.06 | 1.00 / 1.00 |
| bank-plain K8 d16, path | 0.92 | 1.00 | 0.29 | 0.69 | 0.27 | 0.15 | 0.17 | 0.92 / 0.94 |
| rescal d32, edge | 1.00 | 0.05 | 0.04 | 0.48 | 0.50 | 0.54 | 0.06 | 1.00 / 1.00 |
| rescal d32, path | 1.00 | 1.00 | 0.19 | 0.76 | 0.08 | 0.09 | 0.19 | 1.00 / 1.00 |
| mlp d32, edge | 1.00 | — | — | — | — | — | — | 1.00 / 1.00 |

The fit precondition fails in some seeds for `bank-block` path (2 of 4), `bank-plain K8 d16` path (3 of 4),
`bank-plain K4 d16` path (4 of 4) and both whitening arms (4 of 4). Path training spends half the batch on
2-hop queries and fits edges less well at d = 16. Whitening is a **fit failure under the shared recipe**,
not a verdict on whitening, as the contract states. The smoke run showed its loss falling slowest, consistent
with the small entity norms that `YYᵀ ≈ I` implies (d/n ≈ 0.37 squared norm). That cause is not tested.

**Order and identity.** Order compares the score of the correct endpoint with the other order's endpoint, so it
is a ranking read. It is high wherever ranking survives: `rescal` 1.00, `bank-unit` 0.99–1.00, `bank-plain`
path 0.97–0.98, edge 0.68–0.87, `bank-block` 0.63 (edge) and 0.84 (path), whitening 0.52–0.64. Identity exact match (`flip;flip a = {a}`) is 0.00–0.13
latent in every arm except `bank-unit` path (0.31), because predicted sets are far too large.

**Empty queries.** Latent empty rejection at lengths 2–4 is 0.00–0.89 and falls to near zero at length 4 under
edge training. Answers appear where no path exists.

**`rescal` edge at length 3** (0.50–0.54) is an outlier among edge-trained arms and drops to 0.06 at length 4.
It is not examined further here.

## Why the latent readout fails (descriptive)

Per type, the latent readout predicts far more answers than exist. For held-out length-2 types in the primary
path arm, predicted sets average 1–44 entities per type where the oracle has 1–6; edge-trained arms predict up to
86 of 86 (`rescal` edge 80–86 on every type). Edge training gives each entity code a score pattern that is negative almost everywhere. The applied
vector `M_r a` is not an entity code, and nothing trains the next operator on it, so the negative offset is
not preserved after a hop. This is consistent with the review's point that operator products compose signed
scores arithmetically, not as Boolean composition, **[derived; not separately tested]**. In the unit-norm
arm, cosine scoring removes norm effects and ranking largely survives (AP 0.90–0.97); a single global
threshold then fails.

## Similarity (descriptive; no gate)

- **Class recovery from behaviour** is 0.60–1.00, never above the **type-only comparator (1.00)**. Out-of-type
  zeros already separate the four classes, so this read carries no evidence of grouping beyond type.
- **Within-type substitutability** (Spearman against oracle Jaccard) is 0.31–0.80 where defined. It is
  undefined for functional relations, where every distinct pair has Jaccard 0 (334 empty-Jaccard pairs and
  every pair under `step`, `flip`, `parent`-out, `made-in`-in excluded). The fixture is too functional for
  this read to say much.
- **Converse and symmetry.** Behavioural converse agreement (`child` against `parent`ᵀ) is 0.12–0.65 with edge
  training and near zero with path training. Operator converse error is 0.74–1.51, and symmetry error for
  `flip` and `near` is 0.69–1.39, both relative to the operator norm. Operators do not become transposes of
  each other from data alone. As specified, these reads use all n² pairs, including starts outside a
  relation's domain class that are never trained. That dilutes the behavioural correlations; a domain-restricted
  read was not in the contract.
- **Geometry (`bank-unit` only).** Class recovery from code cosine is 0.82–0.89, and agreement between code
  cosine and behaviour within a class is 0.09–0.57 (Spearman). Both are below or near the type-only level.

## Predictions against outcomes

| Prediction | Outcome |
|---|---|
| Bilinear arms fit structured edges | Yes, except whitening and d = 16 path arms |
| Edge-only latent composition degrades with length | It fails from length 2 |
| Entity-set readout tracks edge fit | Yes, exactly when edges are exact |
| Path training helps trained types; held-out open | Trained types 1.00; held-out 0.16–0.47 |
| Whitening narrows the latent/entity-set gap | Not tested: fit failure |
| Dense and block banks fit the dihedral pair | Edges yes; latent order only as ranking |
| MLP composes through the entity-set readout | Yes, 1.00 |

## Learning-rate selection

All three candidates fit the selection criterion exactly (`rescal` edge, seed 449: F1 1.00 at 1e-3, 3e-3 and
1e-2), so the tie rule chose 1e-3. The selection did not discriminate and the recipe is effectively untuned.

## Computation

Measured on the Ryzen 5 3600 with 3 workers, CPU, float32, one thread per worker (runtime JSON).

| Phase | Measured |
|---|---|
| Main run wall | 244 s |
| Total worker CPU | 654 s (training 582 s, evaluation 50 s, selection 16 s) |
| Largest worker peak RSS | 394 MiB |
| Smoke (separate) | 9 s wall, 21 s CPU |

Parameters per fit: `bank-plain` K4 d32 6,880; K8 d32 11,008; K4 d16 2,432; K8 d16 3,488; `rescal` 10,944;
`mlp` 13,345. `bank-block` stores 6,880 but uses only the 512 unmasked basis entries plus entities and
coefficients. Each fit ran 4,000 updates of 64 queries (256,000 query exposures, 22 million candidate
scores). Adam moments are twice the parameter bytes. Checkpoints are in gitignored `runs/`. Quality against cost
is not a useful frontier here: the cheapest exact composer is the entity-set readout over any fitted edge
scorer, which costs |S|·(d² + nd) per hop for bilinear scorers and |S|·n MLP passes per hop for the MLP.

## Limits

- One synthetic fixture with mostly functional relations, d ≤ 32, a single untuned recipe and 4,000 updates.
- The entity-set readout is a diagnostic over a fixed threshold; as a component it would be search over
  entities, which the project has so far kept neural (walker) rather than symbolic.
- The latent failure's cause is described, not isolated: no intermediate-state target or per-hop calibration
  was tested.
- The similarity reads were not informative on this fixture, for the reasons above.

## Next step

The user's. Candidates, not run:

1. **Understand the latent failure first** (the [understand failures](understand-failures-before-remedies.md)
   rule): measure how far `M_r a` lies from the entity codes of its answers after one hop, and whether a
   per-hop calibration (a learned offset, or a threshold relative to the query) recovers the unit arm's
   ranking as sets. No new training needed for the first part.
2. **Accept entity-level hops** and return to the intuition + logic thread with the current readers. Chains
   become walker hops over scored entity sets, which this run shows compose exactly when edges are exact. The
   parked local-step critic diagnostic is then the next logic-line experiment.
3. **Train the intermediate state** (hop targets as soft sets, as Guu et al. and Query2Box do) before any
   integration of operator readers.
