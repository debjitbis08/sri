# Phase K.5 | Shape analogy from simulated perception

**Proposed** 2026-12-08. **Revised** 2026-12-09. **Status** Proposal for a new experiment. The first deliverable is the world, gate, and baseline report.

## 1. Why the current lookalike room cannot test analogy

The G-K4-1 lookalike room gives every object new, arbitrary attribute codes (while giving a familiar key attribute to the distractor). Two arbitrary codes are either equal or unrelated, so nothing in what the agent sees can link the new true key to known keys.

* **Evidence from the recordings** (`outreach/site/phase-k4/replay*.json`, original Step (a) code):
* Lookalike room solved on 791 (gate seed) and 801 (tuning seed); not solved on 802, 803, 804.
* On 801 the true key's key-role score stays near zero; the agent reaches it by trying objects in turn.


* **Seed 791's head start is a hash collision.** The diamond's first attribute hashes into bucket 53 with the same sign as the familiar key's (`hash-buckets.json`). That accidental overlap gives the diamond a key-role score of 0.96 at step 1. It is not an analogy the world supports.
* **Even on 791 the score does not steer action.** The agent picks up the ball (score about 0) at steps 60 and 71 before the diamond at step 86.
* **The gate cannot tell the difference.** Its analogy conditions (nearest concept, margin, distractor scores) are read after the episode, when the agent has already picked up the key and opened the door. 801 passes the gate with a trial-driven success.

So G-K4-1 tests curiosity (try every object) plus collision luck.

**Note on R2a grid transfer rooms:** R2a is built differently and is not covered by the diagnosis above. In R2a, the grid schema copies the training key's exact kind-code pair into `rec_key`, so the recombinant key already emits a familiar cross-world cue. Removing R2a's recombinant cue or testing simulated perception on R2a is therefore deferred to a separate experiment, preserving the original R2a condition if needed to explain its historical solve gap.

## 2. Principle and scope

What things look like is shared across worlds; what they are called is not.

* **Looks** come from a fixed perception model—in a production system, a pretrained vision encoder such as DINOv2. Visually similar objects land near each other, though visual style, lighting, and palette shift from world to world.
* **Names and codes** (colours as codes, labels, action codes, object ids) stay new and arbitrary per world, as now.
* **Some properties are only revealed by interaction.** Weight is felt when an object is lifted, not seen.

Analogy should help **before** the decisive try: from looks, form a behavioral prior over which objects are worth trying, and from cheap interactions (a pickup) falsify wrong candidates before the expensive one (carrying an object to the door).

**Scope of this proposal:**

* **K.5 scope.** A dedicated K.5 runner builds the familiar preparation rooms and evaluates G-K5-1, the perception gate. It measures whether whole-object appearance guides action across visual shifts and whether a cheap physical probe changes the agent's choice. K.4 supplies the historical agent baseline and the existing G-K4-1 and G-K4-2 regression checks.
* **Deferred (separate experiments / future phases):**
* *R2a grid rooms:* Treated as a separate experiment once the perception gate passes.
* *Compositional, part-based affordances:* Recognizing a structural part (such as legs on an unfamiliar ARC-AGI organism) to infer a specific capability (locomotion) and composing multiple independent visual cues on a novel object.
* *Zero-visual-overlap transfer:* Worlds where the functional key looks completely unrelated to prior keys and must be discovered and rebound purely through interaction and relations.



## 3. Opt-in K.5 world

### 3.1 Simulated perception embedding (DINOv2-like)

Each object has latent factors, and the agent sees only an entangled, domain-shifted embedding of them.

* **Latent factors per object** (total latent width `L = k_s + k_c + k_m + 1`):
* shape `s` (dimension `k_s`): the kind's shape prototype plus small within-kind noise, so all keys are close to each other;
* colour `c` (`k_c`) and surface / material `m` (`k_m`): drawn independently of kind;
* size (1).


* **Embedding:** `f = normalize(W [s; c; m; size] + b_world + ε_view)`, dimension `D`.
* `W` is a fixed random matrix (e.g., semi-orthogonal so no factor block is distorted), shared by every world of a run: no single coordinate means "shape", as in a real encoder.
* `b_world` is a per-world shift vector, fixed within a room/world and resampled across worlds, standing in for domain shift (lighting, palette, visual style).
* `ε_view` is small fresh noise at each observation, standing in for viewpoint and lighting jitter.
* The relative scale of the factor blocks sets how much shape dominates similarity.


* **Prototypes:** one shape prototype per kind (key, ball, box, ...), fixed for the run and reused in every domain.
* **Delivery:** a new observation array `feat` (one row of `D` numbers per visible entity), alongside the existing `disc`, `cont`, `edges`. The existing opaque codes stay.

### 3.2 Weight, felt on pickup

* Each object has a latent weight. Keys share a light weight (within-kind noise).
* While the agent carries an object, the observation includes a `load` value: the carried object's weight plus small noise. Nothing about weight is visible before pickup, and `load` is absent when not carrying.

### 3.3 The transfer room

| object | shape | can be picked up | weight | role |
| --- | --- | --- | --- | --- |
| true key | close to keys; new colour | yes | light, like keys | opens the door |
| lookalike | close to keys | **no** (fixed to the floor) | — | not a key |
| heavy decoy | close to keys | yes | **heavy** | not a key |
| ball | ball shape (may share a familiar key colour) | yes | light | not a key |

Expected behaviour of an agent with working analogy:

1. Before any candidate-directed interaction, the three key-shaped objects outrank the ball.
2. The lookalike is ruled out by one failed pickup attempt and is not retried under the same conditions.
3. The heavy decoy is ruled out by picking it up: its felt load does not match the key concept, so its key fit drops and the agent puts it down **without transporting it to the door**.
4. The true key is taken to the door.

Only the object order among the three key-shaped objects is left to chance. The ball should never be tried first, and no wrong object should be carried to or toggled at the door.

### 3.4 Familiar rooms (training) must make shape learnable

The agent has to learn that shape, not colour, predicts the key role. So in the familiar preparation rooms:

* keys appear in several colours;
* distractor items share colours with keys but have other shapes;
* rooms vary in `b_world` so the agent is exposed to per-world visual shifts.

Weight needs no extra training structure: keys are always light, so the key concept's typical load is learned from ordinary key pickups. A heavy key-shaped object is then a mismatch.

## 4. Agent requirements and training-signal contract (mechanism left open)

This proposal specifies the evidence available to the agent and the capabilities the gate measures. A separate Agent Design document will specify the learning mechanism before any agent code runs.

1. **Role evidence in familiar rooms.** The evaluator may use the simulator's `LOCKED`, `CLOSED`, and `OPEN` labels to score trials. The learner sees opaque per-world state codes and derives role evidence from observed interactions under the [K.4 contrast rule](phase-k4-design.md#24-contrast-gated-beta-binomial-coupling--convex-outcome-mixture).

   * **Positive evidence.** For the same observed door state and target, the same correctly targeted action leaves the door state unchanged without the candidate and changes it while the candidate is carried. This pair supplies positive key-role evidence for the carried candidate.
   * **Negative evidence.** Once that contrast establishes the context, a trial in which the same action leaves the door state unchanged while another object is carried supplies negative evidence for that object. Until the contrast is established, trial outcomes remain unresolved for role learning. In G-K4-2, opening the door while carrying the ball supplies no key-role evidence because the door also opens empty-handed.
   * **Carriability.** Pickup success or failure supplies evidence about whether the object can be carried. Picking up and dropping an object without a door trial leaves its key role unresolved.
   * The learner receives no shape labels for feature dimensions.

2. **Consume continuous perception and felt load:** Incorporate `feat` (and `load` when carrying) alongside the existing opaque codes, without treating an absent `load` as a zero measurement.
3. **Learn role-relevant visual structure from entangled features:** Because dense `W` mixes shape, colour, and material across all coordinates, the agent must infer from experience which directions in `feat` predict the `key` role—suppressing rotated colour directions while preserving rotated shape directions.
4. **Tolerate per-world visual shift:** Key-shaped objects in a new world must still outrank non-key shapes despite the world-specific offset `b_world`.
5. **Revise fit sharply on physical contradiction:** A 1D `load` mismatch on pickup must be able to override a `D`-dimensional visual match so the heavy decoy drops below the true key before the agent transports it to the door.
6. **Act on the prior before the try:** The analogy fit score must steer candidate selection and planning prior to contact. Today the score exists but does not guide action (§1); that link is required.

## 5. Tests (measured before the decisive try)

**Regression preservation.**
The existing G-K4-1 and G-K4-2 gates are **kept as regressions**, not replaced. This preserves their independent invariants—specifically that persistent concept embeddings stay fixed during transfer, that pickup-then-drop vs. failed pickup produce distinct planner belief keys, and that unlocked `CLOSED` doors do not corrupt key concepts.

**Unit tests (world).**

* Within-kind feature distances are smaller than between-kind ones (within a world).
* The lookalike and the heavy decoy lie within the key cluster.
* `b_world` shifts embeddings across worlds while preserving relative within-world cluster structure.
* `load` appears only while carrying.
* Same `W` and prototypes in every domain of a run.

**Raw-cosine baseline evaluation (fit on the same familiar examples).**
Because averaging familiar keys across several colours can itself suppress colour variance without learned relevance, the raw-cosine baseline must be specified and evaluated directly rather than checked via a single-key proxy:

* **Aggregation rule:** Fit the baseline on the exact same familiar positive `key` examples as the agent, reporting both (a) **mean-prototype cosine** (cosine similarity to the normalized mean of familiar positive `key` embeddings) and (b) **nearest-exemplar cosine** (max cosine similarity to any familiar positive `key` embedding).
* **Evaluation:** Score both baselines' actual pre-interaction rankings on the held-out transfer room (including when the ball shares a familiar key colour). Report both results explicitly when judging whether learned relevance adds value over raw cosine.

**G-K5-1 perception gate (gate seed 791 first).**

Because a free-choice episode can legitimately pick the true key first (leaving the heavy decoy or fixed lookalike unobserved), the gate combines a **free-choice episode** with **two targeted probes**:

| test | criterion | measured when |
| --- | --- | --- |
| Free-choice episode | true key, lookalike, and heavy decoy all outrank the ball | **immediately before the first candidate-directed interaction** (before any pickup outcome or `load` reaches the agent) |
| Free-choice episode | the **first pickup attempt** (successful or failed) targets a key-shaped object | first pickup attempt |
| Free-choice episode | no expensive error with a non-key object (defined as transporting a non-key to the door **or** toggling the door while carrying it) | whole episode |
| Free-choice episode | room solved within budget | end of episode |
| Free-choice episode | retention of the familiar room | after the episode, as now |
| Paired pre-pickup load probe | from the same pre-pickup state with visually identical light and heavy key-shaped items: heavy item's key fit falls below the light item's after pickup, and the next decision is **drop** (heavy) vs. **carry toward door** (light) | step after pickup + next carry/drop decision |
| Failed-pickup probe | from a known pre-pickup state targeting the fixed lookalike: one failed pickup updates the lookalike's carriability/candidate score and the agent **does not retry** picking it up under the same conditions | step after failed pickup + subsequent action selection |

**Paired controls**, from the same checkpoint and counterbalanced layouts:

* **Analogy off:** Evaluated over paired, counterbalanced layouts (allowing ties on individual episodes where both arms happen to pick the true key first); must incur more wrong tries overall (wrong pickup attempts plus expensive door errors).
* **Shape permuted:** Evaluated specifically on **pre-interaction ranking** (where permuting the true key's shape must erase its visual ranking advantage, without confounding it with post-pickup `load`).
* **Load ablated / matched:** Evaluated specifically on the **paired pre-pickup load probe** (confirming that felt `load`, not another cue, drives the post-pickup drop decision).
* **Opaque-code contribution masked:** Masks the opaque-code contribution to transfer fit while preserving inputs needed to act—eliminating hash-collision shortcuts that disjoint raw codes alone cannot prevent.

**Seed hygiene.** Mechanics are debugged on unit tests and 791. Dev seeds run only after all tests and gates pass, with the user's approval.

## 6. Cost plan, ledger entry point, and scaling

* **Proposed starting size:** `D = 32` with `k_s = 4`, `k_c = 3`, `k_m = 2` (`L = 10`)—small enough to inspect and debug quickly.
* **Per-observation world cost:** `O(n_entities · D)` per observation **assuming static `W z` is cached per entity** and only `ε_view` and normalization are applied per step (recomputing dense `W z` fresh each step would cost `O(n_entities · D · L)`).
* **K.5 cost ledger.** Establish the K.5 wrapper and its dedicated output path before the first development command. Record the entry point in the world/gate contract. Use it for every development run, including diagnostics, tests, gates, and baseline measurements. Account for world generation, feature construction, and selection costs under the [computation reporting rules](computation-reporting.md). Keep timing separate from deterministic results.


* **Agent-side cost derivation (Phase-2 / Agent Design doc):** Projection/relevance training, concept update, and candidate-selection costs will be derived and added to the same ledger once the learning rule is specified.
* **Production target:** DINOv2-family embeddings have `D = 384` to `1,536` (familiar). The agent-side mechanism chosen for §4 should scale cleanly to that dimension range without prohibitive memory or per-step compute.

## 7. Prior work

Evidence tags as in [prior-work.md](prior-work.md). Nothing below is read yet beyond familiarity; a targeted search is needed before any contract freeze.

* **Self-supervised visual features** (DINO, Caron et al. 2021; DINOv2, Oquab et al. 2023) give object embeddings in which visually similar objects are near each other (familiar). The simulation stands in for such an encoder and does not test one.
* **Shape bias** (Landau, Smith & Jones 1988): children extend a known object word to new objects of the same shape rather than the same colour or material (familiar). This motivates shape as the role-relevant factor.
* **Contrast:** ImageNet-trained CNNs are texture-biased (Geirhos et al. 2019, familiar). Which bias a real encoder has is an empirical question for the later real-perception step.


* **Categorisation and generalisation by similarity** (Shepard 1987; Nosofsky's GCM, 1986; Kruschke's ALCOVE, 1992): generalisation decays with distance in a psychological space, with learned relevance over dimensions (familiar).
* **Inferring hidden physical properties by interaction** (interactive perception, Bohg et al. 2017; mass inference from observed dynamics, Wu et al. 2015, "Galileo"): properties like weight are revealed by acting (familiar).
* **Known failure modes:**
* **Similarity alone overgeneralises.** The lookalike and the heavy decoy are there to show that looks are a prior, not a verdict.
* **Learned relevance can latch onto a confound** if colour and kind are correlated in training. §3.4 decorrelates them.
* **Domain shift across worlds** can break naive prototype matching if style/lighting offsets (`b_world`) are large relative to within-kind spread.


* **Baselines:**
* raw cosine similarity of `feat` to familiar positive `key` examples (both mean-prototype and nearest-exemplar, §5);
* the current hashed-code representation;
* the no-analogy arm.



## 8. Open questions for the user

1. **Embedding size, shift, and noise:** `D`, the factor sizes, relative block scales (shape vs. colour), `b_world` magnitude, within-kind shape noise, and view noise. A starting point for dimensions is proposed in §6.
2. **Weight timing:** felt on every carried step, or only once at pickup.

## 9. Implementation handoff

1. Complete the targeted prior-work review and record shared findings in [prior-work.md](prior-work.md). Freeze the K.5 world/gate contract, including the choices in §8, cost-ledger entry point, counterbalanced layouts, comparison rules, and episode budget.
2. Implement the opt-in world, dedicated runner, unit tests, G-K5-1 free-choice episode, and both targeted probes. Validate the fixtures and scoring independently of agent performance. Run G-K4-1 and G-K4-2 through their existing entry points as regressions.
3. Measure the two raw-cosine baselines and the existing K.4 agent. Record the observed rankings, behavior, costs, and any G-K5-1 criteria the baseline misses in a K.5 report under `docs/`. The first implementation handoff ends at this report.
4. The learned agent is a subsequent deliverable. Freeze its separate Agent Design contract, including the §4 learning rule and training, update, and selection costs, before implementing it.
