# JEPA and joint-embedding prediction: reading notes

Added 2026-11-24 during a research discussion, at the user's request. No contract and no run. Evidence tags as
defined in [prior work](prior-work.md).

## Search record

2026-11-24, standard web searches: "I-JEPA Assran 2023 …", "V-JEPA 2 action-conditioned world model planning",
"LeJEPA SIGReg Balestriero LeCun", "How JEPA avoids noisy features … Littwin", "VICReg … Bardes Ponce LeCun",
"LeCun A Path Towards Autonomous Machine Intelligence hierarchical JEPA", "JEPA structured latent space compositional
abstraction relational hyperbolic object-centric slot", "BYOL bootstrap your own latent EMA target". Only abstracts,
search excerpts and secondary summaries were read; no paper's main text.

## Sources

- **[abstract]** I-JEPA ([Assran et al. 2023, arXiv 2301.08243](https://arxiv.org/abs/2301.08243), CVPR 2023): from
  one context block, a predictor predicts the *representations* of target blocks of the same image, produced by a
  target encoder. No hand-made augmentations. Beats pixel reconstruction (MAE) on linear probing and low-shot
  ImageNet; masking design (large semantic targets, spread context) is said to be central.
- **[abstract]** V-JEPA 2 ([Assran et al. 2025, arXiv 2506.09985](https://arxiv.org/abs/2506.09985)): video JEPA
  pretraining, then an action-conditioned predictor (V-JEPA 2-AC, about 300M parameters) post-trained on under 62
  hours of robot video predicts the next frame's representation from the action and earlier states. Planning is
  model-predictive control in the latent space towards an image goal, deployed zero-shot for pick-and-place.
- **[secondary: summaries, not the paper]** LeCun 2022, "A Path Towards Autonomous Machine Intelligence"
  ([OpenReview](https://openreview.net/pdf?id=BZ5a1r-kVsf)), position paper: modules for perception, a world model,
  a cost (intrinsic plus trainable critic), short-term memory, an actor and a configurator; energy-based,
  non-contrastive training; hierarchical JEPA (H-JEPA) where higher levels predict further ahead in more abstract
  representations. No implementation of H-JEPA is cited in these notes.
- **[abstract]** BYOL ([Grill et al. 2020, arXiv 2006.07733](https://arxiv.org/abs/2006.07733)): online network
  plus predictor predicts a slow-moving-average (EMA) target network's representation; no negatives.
  **[search excerpt; not read]** Later work questions which part prevents collapse (the predictor, the EMA,
  batch normalization; [Richemond et al. 2020, arXiv 2010.10241](https://arxiv.org/abs/2010.10241)).
- **[abstract]** VICReg ([Bardes, Ponce and LeCun 2022, arXiv 2105.04906](https://arxiv.org/abs/2105.04906), ICLR
  2022): prevents collapse with an explicit variance term (each embedding dimension's standard deviation kept above a
  threshold) and a covariance term (decorrelate dimensions, from Barlow Twins), beside the invariance term.
- **[abstract]** LeJEPA ([Balestriero and LeCun 2025, arXiv 2511.08544](https://arxiv.org/abs/2511.08544)): adds
  SIGReg, which pushes embeddings towards an isotropic Gaussian, in place of stop-gradients, teacher–student EMA and
  other anti-collapse heuristics; one trade-off hyperparameter, linear cost. Not independently replicated in what I read.
- **[abstract]** Littwin et al. 2024 ([arXiv 2407.03475](https://arxiv.org/abs/2407.03475), NeurIPS 2024): in deep
  linear models, JEPA's objective favours *influential* features (large regression coefficients) and avoids
  high-variance noisy directions, unlike MAE; the bias needs a deep encoder; it can also miss useful features.
- **[abstract]** C-JEPA ([Nam et al. 2026, arXiv 2602.11389](https://arxiv.org/abs/2602.11389)): object-level
  masking on object-centric (slot) latents as a latent intervention; reports about 20% absolute gain on
  counterfactual reasoning over the same model without object masking. **[search excerpt; not read]** Slot-JEPA
  (arXiv 2610.28074) and SD-JEPA (arXiv 2605.31111, latent split into progression and content subspaces).
- **No match found** for a JEPA whose latent space has an explicitly relational, algebraic or hyperbolic structure.
  This is a result of these searches only, not a novelty claim.

## Correspondences with this project

What JEPA demonstrated is representation learning for downstream probes and short-horizon latent planning. Our setting
is told relational facts over discrete entities with codes that must decode to exact sets. The correspondences below
are of design choices, not of results.

| This project | JEPA-family counterpart | Kind of match |
| --- | --- | --- |
| Memory stores codes, not images (user decisions: codes not images; values are sensory traces) | prediction in representation space, not pixel space | same design choice **[familiar]** |
| Relation operator `R(x) →` code of the related set, trained by a mapping loss | conditioned predictor (I-JEPA: target position; V-JEPA 2-AC: action) | same form; a relation plays the role of an action **[derived]** |
| Learned critic over proposals and proofs | trainable critic in LeCun's cost module | analogy, different training signal **[analogy]** |
| Frozen established senses (sense integration plan) | I-JEPA / V-JEPA encoders as reusable frozen features | candidate component, licence unchecked |
| New-entity codes shrink during fold-in; codes fall below a fixed bias | representation collapse / shrinkage when encoder and predictor co-train towards learned targets | analogous failure, weaker form (partial, not total) **[analogy]** |
| Co-adaptive fold-in: operators move, old answers drift (2.2–3.1%) | moving target encoder; EMA target as the stabiliser | analogy **[analogy]** |
| Chains degrade in latent space; decode–threshold–re-encode between hops restores single-hop accuracy | compounding error in multi-step latent rollouts; MPC replans from fresh observations | analogous remedy (return to a grounded state each step) **[analogy]** |

Local results: [multi-step fold-in v1](set-multistep-fold-in-v1-results.md) (new people codes at 0.46 of the
trained median norm), [count-target v1](set-operators-count-target-v1-results.md) (codes weaker against a fixed
bias), [co-adaptive fold-in v1](set-coadaptive-fold-in-v1-results.md),
[re-encoding post hoc](set-operators-reencode-posthoc.md), [natural memory pilot](natural-memory-v1-pilot.md).

## What the literature predicts or explains

- **[familiar]** Co-training codes and predictors against targets that are themselves learned admits degenerate
  low-norm or low-rank solutions unless something holds the spread up. Our class-median norm targets and count
  targets are hand-built instances of that holding term.
- **[derived]** Re-encoding between hops working is expected: any latent rollout drifts off the region where the
  predictor was trained, and snapping to a decoded set returns it there.
- **Nothing found predicts composition of relations.** JEPA results are silent on hop composition, converse or set
  operations; the relation-overlap results are not explained by this literature.

## Known failure modes

- Collapse (total or dimensional) without an explicit regulariser, EMA target or predictor asymmetry; which
  ingredient matters is disputed (BYOL follow-ups).
- Bias towards influential, slowly varying features can drop useful ones (Littwin et al.).
- Latents are not decodable by design; nothing guarantees an exact readout. Our exact-set requirement is outside
  JEPA's scope.
- Multi-step latent prediction compounds error (V-JEPA 2-AC plans with short horizons inside MPC).
- **Local caution:** in the [natural memory pilot](natural-memory-v1-pilot.md) slow (EMA-style) averages of the
  encoder stayed below freezing as a drift remedy. That was encoder copies for memory, not a target for a predictor,
  so it does not rule out an EMA target here, but a contract proposing one must cite it.

## Cheaper alternatives for our failures

- **VICReg variance (and covariance) term** on entity codes: a standard, cheap replacement for class-median norm
  targets against shrinkage. **[hypothesis]** It would hold code spread without per-class statistics; it does not
  address threshold calibration.
- **SIGReg (LeJEPA)**: one-parameter isotropy regulariser; same use, less tuning if its claims hold.
- **EMA target operators** for co-adaptive fold-in: old answers are scored against a slow copy. Compare against the
  existing continuation control and rehearsal; mind the natural-memory caution above.
- **Masked-argument prediction** (a self-supervised relational arm): mask one argument of a told fact and predict its
  code from the rest, as a check on whether our results depend on told supervision.

## Discussion: a space built for abstraction (user, 2026-11-24)

**User's view.** Work in abstract space as much as possible. What JEPA lacks is a different *kind* of embedding
space, one that helps abstraction.

**Notes on it [hypothesis unless tagged].**

- JEPA's latent is a plain Euclidean vector space shaped only by the prediction loss and an anti-collapse term.
  Abstraction, where it happens, is implicit (the influential-feature bias), and no operation on the space is defined.
  The C-JEPA and SD-JEPA lines add structure by *factorizing* the latent (objects; progression vs content), not by
  giving it algebra.
- This project already builds one candidate: entity codes in a linear set space where sets are sums, relations are
  operators, and intersection, union and converse are reachable from shared features and argument-order choice
  (**[read: local results]** [relation overlap v1](relation-overlap-v1-results.md),
  [two-way heads v1](relation-twoway-v1-results.md)). Other established kinds of space with built-in structure for
  abstraction: order and box embeddings (is-a as containment), hyperbolic embeddings (hierarchies), vector-symbolic
  binding (roles and fillers), and the Tolman–Eichenbaum factorization (abstract position separate from sensory
  identity). Each makes one kind of abstraction cheap by its geometry.
- **Two local results qualify "as much as possible".** First, chains in our latent space degrade and are repaired by
  returning to a decoded set between hops, so a purely latent pipeline needs periodic cleanup to a discrete state,
  as V-JEPA 2-AC needs fresh observations in MPC. Second, [two-way breadth v1](relation-twoway-breadth-v1-results.md)
  found breadth dilutes few-row discovery in a fixed code space, so the right kind of space alone did not keep
  common relations within reach; pressure (constraints that make reuse necessary) still seems needed.
- A testable form: a JEPA-style predictor whose target space is our set-operator space (masked-argument prediction
  over told facts, with an isotropy or variance regulariser instead of norm targets), compared with the same predictor
  on an unstructured latent of equal dimension. The question is whether the structured space yields untaught
  composition or converse that the unstructured one does not.


## Outcome of the proposed test (2026-11-24)

[Set-space JEPA v1](set-jepa-v1-results.md): the additive set space composes untaught chains in latent space only with
a linear predictor (F1 0.84); the same space with an MLP predictor does not (0.35), nor does a DeepSets space with
either predictor. Structure has to be shared by the space and the operators. Converse is not reached in any arm.

## Hierarchical JEPA and long horizons (2026-11-24, discussion)

Search: one standard web search, "hierarchical JEPA H-JEPA implementation long-horizon planning latent world model
2025 2026 arXiv". Only search excerpts were read.

- **[search excerpt; not read]** H-JEPA ([arXiv 2610.06805](https://arxiv.org/abs/2610.06805)): hierarchical world
  model learned end to end; the finest level predicts short-horizon latent futures from states and actions; each
  level predicts **in its own latent space** at a coarser stride; Visual AntMaze success 18% → 73% with a three-level
  hierarchy and less planner compute.
- **[search excerpt; not read]** HWM ([arXiv 2604.03208](https://arxiv.org/abs/2604.03208)): hierarchy added at
  inference time (multi-timescale MPC) on pretrained world models (V-JEPA 2-AC, DINO-WM, PLDM); predictors for
  different horizons share one latent space. FF-JEPA ([arXiv 2606.09311](https://arxiv.org/abs/2606.09311)): long
  trajectories split into short optimization problems; preliminary (PushT).
- **Correspondences [analogy].** A long horizon here is a long chain or proof. A coarse level is a macro-relation
  (a composition used as one step) or a subgoal (a middle entity, as in conflict search). The three-level proof
  feedback (hop, composition, answer) is already a hierarchy of feedback, not of models.
- **[read: local]** Relation composition v1: a composition was not reachable as one code in the *same* relation code
  space. H-JEPA's choice of a separate latent space per level is the established form of the alternative.
- **[derived]** In the linear additive set space a macro-operator is exactly the product M_b M_a, so there a
  hierarchy saves hops (compute) and does not add accuracy beyond removing per-hop drift. Its value would show where
  operators are not linear or where search over subgoals is needed.
- **Untested hypothesis.** A coarse level trained on chains generated by rolling out the fine level (no told chains)
  is replay-driven consolidation in the user's sense; the test is depth 4–8 chains: flat latent rollout, flat with
  cleanup, and two-level, with costs.

**Outcome of the hierarchy test (2026-11-24).** [Set hierarchy v1](set-hierarchy-v1-results.md): no gain from a coarse
level in its own or the shared space; latent predictions are decodable but not valid predictor inputs, at both
levels; discrete cleanup between hops is the only repair that held (depth 8, F1 0.91).

**Outcome of the stability test (2026-11-24).** [Set stability v1](set-stability-v1-results.md): two-step rollout
training and a learned cleanup each extend latent chains by one to two hops only; the MLP predictor amplifies the
errors it receives (about 6× at hop 2) and the cleanup removes about a third of them. Projection to the nearest valid
embedding is exact while the margin is positive; rollout training plus projection gives 1.00 at depth 8.

**Outcome of the memory interface studies (2026-11-25).** [v1](memory-interface-v1-results.md),
[v2](memory-interface-v2-results.md), [v3](memory-interface-v3-results.md): a JEPA-style predictor whose query is
snapped to a stored entity code after every hop has no depth problem on known facts (told-row walks exact to depth 64
at n = 1,024). The snap guarantees a valid state, not a right one. With free entity codes untold facts cannot be
inferred and the two-way heads as critic turn wrong snaps into abstentions. With sense-derived, unit-norm codes both the
predictor and the heads infer untold facts; the predictor improves with n (0.81 of untold map rows at n = 1,024) and
the heads do not (0.33), so a veto critic hurts at scale. Adding the two scores over the read's top 8 is best
at n ≥ 256 (0.89). In this direction the predictor plus memory is the proposer and executor of hops. The pair scorer
is useful as a second opinion fused into the score, not as a gate.
