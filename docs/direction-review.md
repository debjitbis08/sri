# Direction review

2026-11-12. A review of the project's direction, with suggestions, written at the user's request. Not a contract.
No training was run. One read of an existing report and the fixture code was made for the tables in finding 1; see
[Reproduce and computation](#reproduce-and-computation). Everything under "Suggestions" is a proposal for the user to
accept, change or reject. None of it is a decision.

Evidence tags:

- **[read]**: taken from a results document or report in this repository (linked);
- **[computed here]**: computed for this review from an existing report or the fixture code;
- **[derived]**: follows from definitions or simple arithmetic stated here;
- **[familiar]**: recalled, primary source not reopened for this review;
- **[hypothesis]**: an interpretation or expectation that no run has tested.

No web search was made. External sources are either already in [prior work](prior-work.md) (section named) or
**[familiar]**. All of them need reading under [literature review](literature-review.md) before any contract.

## Summary

The relation-operator line (2026-11-09 to 2026-11-11) is the most productive thing the project has found for
relational behaviour, and its algebra is worth keeping. But it stores particulars in a dense linear space whose
capacity grows in proportion to its dimension, and the eight fold-in studies have been tuning around that instead of
testing the goals.

Suggested course:

1. Close the fold-in line with one control run and a checkpoint document.
2. Split the core code into a position code and an identity code, bound in memory, and store facts as memory writes.
3. Train the core on a stream of fresh instances, so that it cannot hold particulars.
4. Make rules (relations among relations) the core's job, and re-test the everyday-world failures that motivated
   the code space.
5. For sparse readers: first test whether the pressure survives more than one concept, then point the readers at
   operator responses instead of raw coordinates.

## Goals used for this review

The program documents ([research program](research-program.md), [roadmap](roadmap-v0.1-historical.md),
[open problems](open-problems.md)) were last changed on 2026-10-23 to 2026-10-25 and describe the reachability
baseline. The goals below are taken from the user's later directions as recorded in the design notes and results:

1. **Relational structure that transfers**, learned from examples, universal (no built-in relational form) and
   purely neural.
2. **Structure in the core, particulars in memory**, combined in the forward pass, with senses reused from
   established models ([sense integration plan](sense-integration-plan.md)).
3. **New learning without losing old.**
4. **A mechanism that scales**, with the original ambition of running on a consumer CPU.
5. **End use (user, 2026-11-12):** real-world reasoning and math and science reasoning.

## What is working

All **[read]**.

- **Untaught composition.** With the mapping loss, a linear shared bank passes every gate at d = 64 for 86 entities
  (3 of 4 seeds; held-out 2-hop 0.93, 3-hop 0.97, 4-hop 0.99) with no combination taught
  ([set operators v1](set-operators-v1-results.md)).
- **Chains repaired by re-encoding.** Decoding to a boolean set and re-encoding between hops restores chains up to
  single-hop accuracy (copies8 d = 384 `child/child/child` 0.11 → 0.98;
  [post hoc](set-operators-reencode-posthoc.md)).
- **Relation meaning from geometry.** Gates on the operator-response profile let held-out relations reuse taught
  types on unseen copies (agreement 1.000). Typed transpose answers converse queries at F1 0.98–0.996 with no
  converse data. The raw-code control fails ([types from operator geometry v1](set-types-geometry-v1-results.md)).
- **Sparse fan-in with disruption gives cross-sense transfer.** Taps → withheld Chinese forms 0.05 → 0.70 at one
  coordinate per operand, replicated on seeds 230–239 ([RigL at one dimension](fan-in-pilot-v1-rigl1-results.md),
  [fixed coordinate](fan-in-pilot-v1-fixed-results.md)).
- **Memory on frozen senses does not drift.** With a kept centre per fact, 0 of 5,400 query reads change when
  centres open or the gate refits ([stable pilot](sense-stable-v1-pilot.md)). Recalled dot values, read through the
  current core, answer taps at 0.94–0.95 ([sense memory core pilot](sense-memory-core-v1-pilot.md)).
- **`sparse48` on frozen DINOv2 and TrOCR features** reads withheld Devanagari at 0.95 against 0.32 for its own
  encoder ([sense core pilot](sense-core-v1-pilot.md)).
- **The method.** Frozen contracts, reviews, exact reproduction checks, kept negative results and reported costs.

## Findings

### 1. Capacity is linear in the number of entities, even for one hop

**[computed here]** from `reports/set-operators-scaling-v1-summary.json`: seed means at 16,000 updates, standard
loss, shared bank, arranged by the ratio d/n. Each cell's d is 16, 24, 32, 48 or 64 times the scale s.

Single-hop set F1, copies family:

| d/n | n = 86 | n = 172 | n = 344 | n = 688 |
|---|---|---|---|---|
| 0.09 | | 0.21 | 0.21 | 0.22 |
| 0.14 | | 0.32 | 0.32 | 0.38 |
| 0.19 | 0.50 | 0.49 | 0.51 | 0.52 |
| 0.28 | 0.77 | 0.74 | 0.79 | 0.77 |
| 0.37 | 0.87 | 0.87 | 0.91 | 0.92 |
| 0.56 | 0.98 | 0.96 | 0.99 | 1.00 |
| 0.74 | 1.00 | 1.00 | 1.00 | 1.00 |

Edge F1, copies family:

| d/n | n = 86 | n = 172 | n = 344 | n = 688 |
|---|---|---|---|---|
| 0.19 | 0.35 | 0.35 | 0.37 | 0.35 |
| 0.28 | 0.73 | 0.70 | 0.70 | 0.68 |
| 0.37 | 0.82 | 0.81 | 0.86 | 0.88 |
| 0.56 | 0.97 | 0.93 | 0.97 | 0.99 |
| 0.74 | 1.00 | 1.00 | 1.00 | 1.00 |

Single-hop set F1, grown family (n = 86, 174, 350, 702):

| d/n | s = 1 | s = 2 | s = 4 | s = 8 |
|---|---|---|---|---|
| 0.19 | 0.50 | 0.52 | 0.51 | 0.54 |
| 0.28 | 0.77 | 0.75 | 0.80 | 0.85 |
| 0.37 | 0.87 | 0.86 | 0.90 | 0.93 |
| 0.56 | 0.98 | 0.97 | 0.99 | 0.99 |
| 0.74 | 1.00 | 1.00 | 1.00 | 1.00 |

Stored parameters at the passing end of each bracket (code table n·d plus bank 4·d²):

| Fixture | n | Facts | d | Parameters | Per fact | d² per hop |
|---|---|---|---|---|---|---|
| base | 86 | 284 | 64 | 21,888 | 77 | 4,096 |
| copies2 | 172 | 564 | 128 | 87,552 | 155 | 16,384 |
| copies4 | 344 | 1,125 | 256 | 350,208 | 311 | 65,536 |
| copies8 | 688 | 2,261 | 384 | 854,016 | 378 | 147,456 |
| grown8 | 702 | 2,363 | 384 | 859,392 | 364 | 147,456 |

Readings:

- **The columns coincide.** Accuracy of a single hop is, to a first approximation, a function of d/n over an
  eightfold range of n. Eight identical copies of one structure cost eight times the dimension. Nothing is shared
  across copies in the entity codes.
- **Re-encoding between hops does not remove the requirement**, because the single hop itself needs the dimension.
- **Cost against the facts stored.** At copies8 the model holds 378 parameters per fact, and a hop costs 147,456
  multiply-adds against about 3 for sparse traversal ([scaling results](set-operators-scaling-v1-results.md),
  **[read]**). The eight dense boolean matrices would take 462 KiB; the parameters take 3,336 KiB as float32.
- **Extrapolation [derived].** With d = 0.55 n, the bank holds 1.2 n² parameters and the code table 0.55 n². At
  100,000 entities that is d ≈ 55,000 and about 12 billion bank parameters. With the report's fitted exponent of
  0.85 instead of 1, d ≈ 26,000 and about 2.8 billion.

Caveats:

- Every scale was budget-limited, and the brackets are half-octave, so d at the passing end overstates d\*.
- At fixed d/n, single-hop accuracy rises slightly with n at d/n ≥ 0.14. That agrees with the report's exponent
  below 1 (interval [0.66, 1.00]).
- Held-out latent 2-hop F1 coincides less closely. In the copies family it falls from 0.38 to 0.23 across n at
  d/n = 0.19, and is 0.87–0.92 at d/n = 0.56. The snippet below prints it.
- The frozen rule called growth undetermined and proposed larger fixtures or a finer grid. Neither was run. The 26
  studies and notes indexed after scaling v1 use the same recipe on fixtures at or just under the measured bracket.

### 2. The fold-in series is probably measuring that capacity

**[read]**, from [new entities v1](set-new-entities-v1-results.md), [scale, long](set-new-entities-scale-long.md)
and [co-adaptive fold-in v1](set-coadaptive-fold-in-v1-results.md). The contract's bar is a changed fraction of at
most 1% among old queries that should not change.

| Variant (d = 384) | Operators | New copy, single-hop F1 | Old answers changed |
|---|---|---|---|
| `fold-in` (base loss) | frozen | 0.69–0.72, not placed | 1.6–1.9% |
| `fold-in-bce` | frozen | 0.98–0.994 | 1.5–2.2% |
| norm-held undetached mapping, from BCE codes | frozen | 0.985–0.99 | 1.0–1.6% |
| `ops-interleaved`, 18,000 updates | moving | 0.98–0.995 | 2.2–3.1% |
| `ops-v1replay`, 9,000 updates | moving, 1/9 replay | 0.96–0.99 | 18–25% |
| `all-interleaved`, 18,000 updates | everything moving | 0.944–0.948, just under | 1.7% |

- Every variant that places the ninth copy fails the 1% bar, whether the operators are frozen (through new entities
  entering old answers) or moving (through drift).
- **[computed here]** Adding the copy moves d/n from 0.558 to 0.496, onto the steep part of the tables above.
- **[derived]** The mapping term asks each relation's operator to send n codes to n targets. With the shared bank
  that is 8·n·d equations for 4·d² unknowns, a ratio of 2n/d = 3.6 at copies8. The system is already
  over-determined, so each added entity changes the residuals of the old ones. The membership loss is a set of
  inequalities, so this is a reason to expect interference, not a proof of it.
- **[hypothesis]** The 1–3% is the cost of load in a dense linear store, not a property of any one fold-in
  procedure.

What this reading does not cover:

- The failure of the base loss to place the copy with frozen operators is not capacity. `refit-copy7` fails at
  constant n, and the [mapping post hoc](set-new-entities-mapping-posthoc.md) traced it to the detached mapping
  term's update field.
- No arm has headroom (for example d = 512), there is no continuation without the new copy, and there is no
  nine-copy fit from scratch at d = 384. So the reading is untested.

The underlying point is architectural. Entity identities and who is related to whom are both stored in jointly
trained dense parameters of fixed dimension. The [design note](relation-algebra-code-space-notes.md) itself says
"Arbitrary facts belong in memory, structure in the operators." Who is whose parent is an arbitrary fact.

### 3. The failures that motivated the code space have not been re-tested

The design note listed five failures, each a relation-algebra operation. **[read]** for each cell.

| Failure | Where it was measured | In the set-operator line now | Re-tested where measured |
|---|---|---|---|
| Composition (R ; S) | Everyday relations v1–v3, multi-step reader, conflict search | Chains compose from single facts; every edge is told | No |
| Inverse, symmetry | Everyday v1 (every reversed opposite rejected); relations as objects v1 (0.52); amortized introduction v1 (0.50) | Typed transpose, converse F1 0.98–0.996 | No |
| Equality not transitive | Equality diagnostics v2 (a tolerance relation) | Not addressed | No |
| Is-a not inherited | Rule application v1 (is-a closure 0.43–0.46) | Not addressed | No |
| Applicability | Type meanings v1 (held-out relations 0.35–0.41) | Response-profile gates reuse taught types (agreement 1.000) | No |

- The set-operator fixture tells every edge. Held-out items are combinations, never facts. So no result in the line
  tests inference of an untold fact.
- The relation-level question the user named as the problem (a relation's meaning as its relations to other
  relations) has not been revisited in the new space.
- One existing number shows the gap. With `child` withheld for the new copy, it was supplied at 0.09–0.15
  ([new entities v1](set-new-entities-v1-results.md)), although `child` is the transpose of `parent` in all eight
  trained copies and typed transpose is exact. The system has the operation and has not learned the rule.
- Learned converse maps do not carry to held-out relations (`sandwich` −0.39, `net-1` −0.69 against transpose;
  [converse v1](set-converse-v1-results.md)).

### 4. The executor that works is close to what was ruled out

**[read]** Calibrated per-relation thresholds, a score against every entity at every hop and a built-in stop rule
beat every learned alternative: no learned processor outperforms hard re-encoding
([processor v1](set-processor-v1-results.md)), and every learned controller stops after 1–2 hops on closures the
built-in rule runs exactly ([controller v1](set-controller-v1-results.md)).

As it stands this is traversal over compressed adjacency matrices, the neighbour the design note warned about
(TensorLog). It counts as purely neural only if the cleanup step is a network: the memory. That is a decision for
the user (see [Decisions](#decisions-that-are-the-users)).

### 5. The three lines do not meet

| Line | World | Components | Last extended |
|---|---|---|---|
| Senses, memory, sparse core | Counts in collections, taps and scripts; natural images | `sparse48`, kept-centre memory, frozen DINOv2 and TrOCR | 2026-11-05 |
| Dual-route testbed | Everyday world, one-hot entities | Intuition and logic routes, arbiter, walker, composition critic, applicability gate | 2026-11-07 |
| Set operators | Synthetic people, objects, places and positions | Entity code table, operator bank, mapping loss, hard re-encoding, response-profile gates | 2026-11-11 |

They share no fixture and no trained component. The user's rule is to stay on the testbed until the relational
component is stable, so this is not a call to integrate with `sparse48` now. But the set-operator line has also not
returned to the dual-route testbed, which its own contracts name as the destination.

### 6. Process

- **Pace against confirmation.** 546 commits between 2026-10-23 and 2026-11-11. The set-operator line's evidence is
  four seeds (450–453), mostly on one fixture. Most memory pilots use two seeds (392, 393). The
  [number-line checkpoint](number-line-checkpoint.md) already records reused seeds for that line.
- **No checkpoint for the set-operator line.** The number line and the linear line each got one. This line has 26
  indexed studies and notes, each ending in a local next step.
- **Program documents are stale.** README, research program, roadmap and open problems date from 2026-10-23 to
  2026-10-26.
- **Not synced.** At the start of this session `main` was 85 commits ahead of `origin` (last pushed 2026-11-07), and
  25 files were untracked, mostly reports from the fold-in studies and the
  [upward-hop note](set-operators-upward-posthoc.md) with its runner.

## Suggestions for the programme

### A1. Close the fold-in line with one run, then write a checkpoint

- Add the continuation control the co-adaptive results already ask for (the same interleaved run on eight copies
  only).
- Add the same co-adaptive arms from a d = 512 base (d/n = 0.66 after the ninth copy).
- Optional: a nine-copy fit from scratch at d = 384, as the reference for what the recipe can hold at that load.
- **Reading:** if the changed fraction falls at d = 512, the 1–3% is capacity. If it does not, finding 2 is wrong
  and the drift belongs to the procedure.
- **Cost (estimate from measured per-update times, 81 ms at d = 512 with five workers loaded):** about 22 minutes
  per base fit and 35–40 minutes per 18,000-update arm, so two to three hours on four workers.
- Then write a set-operator checkpoint in the manner of the number-line one.

### A2. Store facts as memory writes

**[hypothesis]**, built from existing components.

- One unit per fact. The key is the relation and the source code, the value is the target code, and a unit fires
  when its key matches the current set code above a threshold.
- A hop is the sum of the fired units' values: M_r c = Σ_f v_f · [k_fᵀ c > θ]. With orthonormal keys this is the
  exact construction in [set operators v1](set-operators-v1.md). The per-unit threshold is the cleanup, on the key
  side.
- Converse swaps key and value. The response profile (which relations' units fire) still gives types.
- A new copy is a set of local writes. No shared weight moves, so there is no drift. Interference is limited to new
  keys that match old queries, as in the stable pilot (48 of 5,400 strong reads, up to −0.04).
- **What it leaves unsolved, on purpose:** untold facts. That is the core's work (A3).

Expected dimension **[derived]**, for random unit keys and a threshold at one half: a non-member's match has
standard deviation √(m/d) for a set of m members, so reliable membership needs d ≥ 4z²m, with z set by the tolerated
false firings over the candidates (z ≈ 3.7 for 10³ candidates, 4.75 for 10⁵, at 0.1 expected false firings per
query). That is 55 to 90 dimensions per set member.

- For sets of 16 this is 900 to 1,400 dimensions, more than today's 384 at n = 688. No saving is predicted at the
  present fixture size. The learned codes at d = 384 decode sets of 9–16 about as well as this estimate allows.
- The predicted difference is the growth law (logarithmic in n, against proportional to n) and the locality of
  writes.
- The limiting case holds a set as the pattern of active memory units, with no superposition. A hop is then sparse
  traversal over active units, which is the local-work bound of [research program](research-program.md) §4.3.

Test: against the trained bank on the set operators v1 gates across d, on copies8 and grown8, then on the ninth
copy. This makes the trained bank a comparison arm, which is a deviation from the current components.

### A3. Give the core the rules

- **Fixture.** 40–60 relations derived from about ten by converse, composition, symmetric closure and restriction
  to a type, so the relation level is not starved. The design note already warns that the meta level is starved
  while relations are few; the current fixture has eight.
- **Tests.**
  - Withheld derived relations supplied on a new instance (`child` from `parent`, `near` from `step`).
  - A relation introduced only by a statement behaves correctly, with shuffled-statement controls. Amortized
    introduction v1 left inverses at 0.50.
- **Measures.** Untold facts supplied; memory units freed when a rule replaces stored facts (the user's framing:
  limited memory drives consolidation); old answers unchanged.
- **Mechanism, for the user to decide.** A rule as a learned selection over the algebra's own operations (apply,
  transpose, compose, type gate). Transposition generalized where learned converse maps did not.

### A4. Re-run the everyday-world failures with the typed algebra

One contract, with the existing readers as the baseline. Reads: held-out inverses, symmetry, order, grandparent and
ancestor chains, applicability on held-out relations (0.35–0.41), and "dog flies" against "eagle flies"
(0.51–0.58). The everyday world has untold true facts, so this is also the line's first test of inference.

### A5. Two standing rules

- **Scaling as a gate.** A mechanism whose needed dimension exceeds n/4 at the largest fixture does not become the
  base for further studies. Every result reports parameters per fact and cost per hop against sparse traversal.
- **Confirmation before building.** The mapping-loss composition, the types from operator geometry and hard
  re-encoding get fresh seeds and a second fixture before more is built on them.

### A6. Housekeeping

- Push the 85 commits and commit the untracked reports.
- Replace the stale status in README, roadmap and open problems with a one-page current program statement: goals,
  target architecture, what is established and what is not, and stop rules.

## Suggestions for the core code space

The end use is real-world reasoning and math and science reasoning. Those need, beyond what the space has now:
variables and binding, analogy across instances of one structure, conjunction and negation, quantities and
functions, and events with more than two participants.

### B1. Split the code into position and identity, and bind them in memory

**Terms.** A *position code* says what place a thing holds in a relational structure (root of a family tree, an
owned object). An *identity code* says which thing it is. The Tolman–Eichenbaum Machine calls them the structural
and sensory codes.

Evidence that the current code mixes the two:

- **[computed here]** Finding 1: the dimension follows the number of entities, not the size of the structure.
- **[read]** Raw codes carry copy identity (objects 0.93–1.00) and type only weakly (0.35–0.71). The
  operator-response profile carries type (0.97–1.00) and no copy identity
  ([geometry post hoc](set-types-geometry-posthoc.md)). A position-like code with identity stripped already exists
  in the trained system, as a derived quantity that nothing uses as the code.
- **[read]** [Fold-in lessons](fold-in-ml-lessons.md): one code is operator input, mapping target, candidate answer
  and source of type features, and their preferred geometries may conflict.

Design:

- A small position code that the operators act on.
- An identity code from the frozen senses (a free code in synthetic worlds).
- Memory holding (context, position) ↔ identity, where a context is one instance: a family, a situation, a problem.
- A new instance is a set of memory writes with the operators untouched. Placing a new entity becomes recognizing
  which known position it holds, not fitting a new vector.

Fit with decisions already made: conjunctive addresses (core plus sensory code) are approved, and values are
sensory traces read through the current core. That is this binding. [Prior work](prior-work.md) already records the
Tolman–Eichenbaum Machine as learning "a structural code once" and binding new sensory objects to it, and names it
as a strong comparator.

Why binding has to be more than addition **[derived]**: if a code were the concatenation of position and context,
the sets {(c₁, p₁), (c₂, p₂)} and {(c₁, p₂), (c₂, p₁)} would have the same sum. Sets that mix contexts need a
conjunctive key or a gate. The scaling report already found mixed sets below windowed sets at every bracket point.

Why it matters for the end use:

- A variable is a position with nothing bound.
- A rule or a law is a statement over positions, applied by binding.
- An analogy is two situations that share positions.
- An event with several participants is a context with a position per role.
- The rule critic lacked exactly this: 38.9% of relation substitutions were accepted, and variable renaming changed
  15% of verdicts ([binding v1](rule-critic-binding-v1-results.md),
  [diagnostic v1](rule-critic-diagnostic-v1.md)).

First test, on the copies fixture, with three arms: the current flat code, positions told (an upper bound and a
comparison only), and positions learned. Reads: dimension needed against the number of copies, the ninth copy with
frozen operators, and whether withheld `child` is supplied. Predictions **[hypothesis]**: the position dimension
stays near the base's 48–64 whatever the number of copies; the ninth copy is placed with no operator change.

Open design question: whether the context is told per episode or inferred. Telling it is natural (facts arrive in
situations) and should be the first arm.

### B2. Train the core on a stream of fresh instances

- Each episode brings a new instance whose identities go to memory. The core's weights change only across episodes,
  so the core cannot hold particulars.
- This is the amortized-introduction lesson (behaviour can only come from what is said) and the fold-in lessons'
  "trained to acquire" applied to the whole base.
- **[read]** After convergence, a reset copy is re-acquired within a few hundred updates while the operators train
  ([extensible base v1](set-extensible-base-v1-results.md)). The structure is there to be reused.
- Vary the instances (tree shapes, missing members, extra relations), so positions are graded. Real situations are
  never exact copies, and exact copies would let a lookup of positions pass.

### B3. Add set operations at the cleanup step

- **[read]** The design note records that the model supplies none of relation algebra's boolean operations.
- Reasoning needs conjunction and negation ("parents who own nothing").
- After hard re-encoding these are threshold operations on memberships: intersection, union, and complement within
  a type, with the type gates supplying the universe.
- **[familiar]** With them the algebra reaches the three-variable fragment of first-order logic (Tarski and
  Givant, as cited in the design note). Transitive closure still needs iteration.
- Test: conjunctive and negated queries, as in complex query answering (Query2Box, BetaE and GNN-QE are in prior
  work under the set-operator entries).

### B4. Bring quantities into the same space

Speculative.

- **[read]** Set-code scale tracks multiplicity ([score post hoc](set-operators-score-posthoc.md),
  [count target v1](set-operators-count-target-v1-results.md)), and `step` is already a successor on a cycle.
- Test whether `more` and `same number`, learned on sets of people, transfer to sets of objects, and whether "add
  one member" composes as the successor did under the multi-step objective.
- If they do, the number line becomes part of the relation space and not a separate ordered array.
- For science: units are types, which the type gates already represent. Magnitudes need an ordered operator.

### B5. Pick target tasks now

Each rung asks the same thing, a new instance of a known structure handled by binding:

1. Kinship with facts given at question time (CLUTRR, in prior work), with length generalization and published
   baselines. The project has no external benchmark yet.
2. Orders and counting (the number world).
3. A finite group's table with held-out entries, where composing operators is the whole task. The fixture's
   dihedral relations are a first case.
4. Typed quantities: units as types, laws as relations among quantities.

### Scaling of the proposals

**[derived]** for the orders; the constants are **[hypothesis]**. n entities, F facts, p positions in a structure,
m the largest set, K bank size.

| Design | Persistent storage | Per hop | New instance |
|---|---|---|---|
| Current (d ≈ 0.55 n) | n·d + K·d² = Θ(n²) | d² + n·d = Θ(n²) | Shared weights move |
| Facts in memory (A2) | F·(2d + 1) with d = O(m·log n) | Units scanned × d; fewer with learned addressing | F local writes |
| Split code (B1) | Operators K·d_s² with d_s set by p and m; one binding per entity | d_s², plus one memory read per member | One binding per entity |
| Rules (A3) | One selection per derived relation | As its operations | None, if the rule holds |

## Suggestions for the sparse reader work

What is established **[read]**:

- Restricting what a reader sees, plus periodic disruption, gives transfer. Taps → withheld Chinese: dense 0.13,
  random sparse 0.12, RigL 0.66, one fixed coordinate 0.76 ([analysis](fan-in-memory-analysis.md)).
- Random persistent sparsity alone does nothing. Dense readers reset at the same rate gain nothing. Resetting or
  moving sparse connections does most of what RigL does ([reset](fan-in-pilot-v1-reset-results.md),
  [erasure](fan-in-pilot-v1-erasure-results.md)).
- `sparse48` has the highest transfer in both limited-memory cohorts ([results](limited-memory-v1-results.md)).
- The cost is collapse. At the senses, with one relation and one coordinate per operand, the top direction held
  0.88–0.93 of the variance and identity was lost. Reading four coordinates removed it
  ([sense relational pilot](sense-relational-v1-pilot.md)). In the number world, taught matching and retention
  fall.

### C1. Settle whether the pressure survives more than one factor

- Every positive result is on one concept with nine values. The relational core needs many independent factors.
- Run a two-factor world (count × kind, or the everyday world's kind, size and colour) with a reader per relation
  at fan-in 1 to 4 with resets.
- Two outcomes. Each relation's readers settle on their own coordinates, which is the per-relation similarity the
  design note wanted (robin and penguin alike under is-a, unlike under can-fly). Or the code collapses to one
  factor.
- Put the parked dense arms in the same run: a shared low-rank projection and group lasso
  ([notes](sparse-fan-in-versus-overparametrization-notes.md)). They show whether the effect is a narrow shared
  channel or axis alignment. That decides whether it can coexist with operators that mix coordinates.

### C2. Read operator responses, not raw coordinates

Three results agree **[read]**:

- Fixed geometry transferred where the generic comparator on raw codes did not
  ([generic relations v1](generic-relations-v1-results.md)).
- Cosine won at the senses, and the user's rule is that sense readers read cosine first.
- Types are exact from the response profile and unreadable from raw codes. **[derived]** The profile ‖M_r x‖ is
  quadratic in the code, so no linear read of the code recovers it.

This is the relational bottleneck already in prior work ("Relation codes, relational bottleneck and context
normalization": ESBN, CoRelNet, Abstractors). The sparse reader becomes a unit that reads a few responses. Truth
judgments, type gates and the consistency critic would all be sparse readers over responses.

First test: hard fan-in on the response profile against the gate-mass penalty in the types study, which is already
a soft version of it.

### C3. Make the operators sparse

- With a small position code, an operator row reading k coordinates costs d_s·k per hop instead of d².
- The design note's block-diagonal and sparse operator hypothesis has not been tested in the set line. The first
  operator-space check had a block arm for the bilinear scorer only.
- This would give the CPU goal its first measured number. Sparse masks currently run as dense operations
  ([completed core note](completed-core-versus-language-models.md)).

### C4. Treat disruption as the general pressure

**[hypothesis]** Reader resets made the code carry meaning that a fresh reader can use. Fresh instances per episode
(B2) would make the operators carry structure that fresh bindings can use. Both reset what should not hold the
knowledge, so that what persists must. The project's notes already place the reader result in the
forget-and-relearn literature ([notes](forget-relearn-iterated-learning-notes.md)).

### C5. Keep `sparse48` as the host where senses meet the core

It works on frozen sense features and has the best transfer among the tested hosts. It should not be extended
further in the number world until C1 is answered.

## Suggested order

1. Housekeeping (A6): minutes.
2. Close fold-in (A1) and write the checkpoint.
3. Two small tests, independent of each other: the split-code test (B1) and the two-factor reader test (C1).
4. If B1 holds: facts as memory writes (A2) with fresh-instance training (B2), then sparse operators (C3).
5. The rule fixture (A3), set operations (B3) and the everyday-world re-test (A4).
6. A confirmation contract (A5) for whatever the next studies build on.

B4 and B5 can be designed alongside and need no run yet.

## Decisions that are the user's

1. Whether to split the code (B1). It replaces the single entity table, a deviation from the current components.
2. Whether the trained operator bank becomes a comparison arm (A2).
3. Whether thresholded cleanup counts as purely neural when it is the memory network (finding 4).
4. Whether a rule may be a learned selection over the algebra's own operations (A3). This is not the fixed
   vocabulary of relation properties the user rejected on 2026-11-06, but it is a small fixed set of operations.
5. Whether a context is told per episode (B1).
6. Which target tasks to adopt (B5).
7. Whether to push now (A6).

## Prior work named here

Nothing was searched or reopened for this review.

| Source | Where | Tag here |
|---|---|---|
| Tolman–Eichenbaum Machine (Whittington et al. 2020) | prior work, two entries | as recorded there |
| Relational bottleneck, ESBN, CoRelNet, Abstractors | prior work, "Relation codes, relational bottleneck and context normalization" | [familiar] there |
| Tensor product and holographic representations | same section | [familiar] |
| CLUTRR (Sinha et al. 2019) | prior work | as recorded there |
| Query2Box, BetaE, GNN-QE, CQD | prior work; [multi-hop prior work](multi-hop-processing-prior-work.md) | as recorded there |
| TensorLog | design note, set operators v1 | [familiar] |
| Tarski and Givant (three-variable fragment) | design note | [familiar] |
| Forget-and-relearn, iterated learning | [notes](forget-relearn-iterated-learning-notes.md) | [read] there |
| Sparse distributed memory and Hopfield-type associative memory, for A2 | not yet in prior work | [familiar] |
| Compressed sensing bounds on superposed sets, for A2 | not yet in prior work | [familiar] |

What each proposal adds beyond prior work is not claimed. As far as recalled, A2 and B1 are established designs
(key-value associative memory; structural and sensory codes bound in memory) applied to this architecture.

## Limits of this review

- The test suite was not run and no experiment was re-run.
- Most results were read through the [experiment index](experiment-index.md) summaries. Read in full: research
  program, roadmap, number-line checkpoint, the relation-algebra design note, fold-in lessons, the scaling results,
  the co-adaptive results, the upward-hop note and the sparse fan-in notes. A summary can omit a caveat that the
  full results document carries.
- Finding 2's capacity reading, and every prediction under A2, B1, B2, C1 and C4, is an inference that no run has
  tested.
- The tables in finding 1 are at one budget (16,000 updates) and one loss.

## Reproduce and computation

The tables in finding 1:

```bash
.venv/bin/python - <<'EOF'
import json, sys
sys.argv = ['x']
from experiments import set_scaling as S
s = json.load(open('reports/set-operators-scaling-v1-summary.json'))
c = s['conditions']
fams = {'copies': ['base', 'copies2', 'copies4', 'copies8'], 'grown': ['base', 'grown2', 'grown4', 'grown8']}
for fam, fxs in fams.items():
    print(fam, 'n =', [S.get_fixture(f).n for f in fxs])
    for key in ['single_hop_set_f1', 'edge_f1', 'held2_f1']:
        print('  ', key)
        for mult in [4, 6, 8, 12, 16, 24, 32, 48, 64]:
            row = []
            for f, sc in zip(fxs, [1, 2, 4, 8]):
                d = str(mult * sc)
                t = c[f'{f}/bank/std/16000']['table']
                row.append(f"{t[d]['mean_values'][key]:.3f}(d{d})" if d in t else '   -   ')
            print(f'    d/n~{mult / 86:.2f}: ' + '  '.join(row))
for f in ['base', 'copies2', 'copies4', 'copies8', 'grown4', 'grown8']:
    fx = S.get_fixture(f)
    F = sum(int(fx.A[r].sum()) for r in S.RELS)
    d = s['brackets'][f]['d_hi']
    p = fx.n * d + 4 * d * d
    print(f, 'n', fx.n, 'facts', F, 'd', d, 'params', p, 'per fact', round(p / F), 'd2', d * d)
EOF
```

Computation: one process, one read of the summary report and six fixture constructions. 3.7 s wall and 424 MB peak
RSS, including the library import. No fits, no optimizer updates, no selection. The run was not repeated for
timing. Nothing is stored beyond this document.
