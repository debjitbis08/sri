# Split code v1: position codes per context, shared operators (contract)

2026-11-14. Frozen when committed with `experiments/set_split_code.py`. Takes up suggestion B1 of the
[direction review](direction-review.md), after the [set-operator checkpoint](set-operator-checkpoint.md) closed
the fold-in series. The user said "go ahead with B1" without ruling on the three design questions put to them.
The choices made here on their behalf are listed under [Decisions taken at the go-ahead](#decisions-taken-at-the-go-ahead)
and can be reversed.

## Background

- **[read]** In the flat code, single-hop accuracy is a function of d/n: the passing dimension is about 0.55 n over
  n = 86 to about 700, and eight identical copies of one structure cost eight times the dimension
  ([scaling v1](set-operators-scaling-v1-results.md); direction review, finding 1).
- **[read]** A ninth copy added to a trained copies8 system damages old answers in proportion to the load d/n
  ([fold-in headroom v1](set-fold-in-headroom-v1-results.md)).
- **[read]** A relation withheld for a new copy is not supplied: `child` is answered at 0.09–0.15 although it is
  the transpose of `parent` in every trained copy ([new entities v1](set-new-entities-v1-results.md)).
- **[read]** The raw code carries which copy an entity is in, and nothing in the system uses a code that is free
  of it ([geometry post hoc](set-types-geometry-posthoc.md)).
- The review's B1: operators act on a small **position code**; which entity holds a position in which
  **context** (one instance of the structure) is kept in memory. Reading notes:
  [split code prior work](split-code-prior-work.md).

## Questions

1. **Dimension.** With one table of position codes per context, one operator bank for all contexts, and decoding
   only over the entities of the query's context, does the passing dimension stay at the one-context value as
   contexts are added?
2. **Shared positions.** Do the contexts' tables come out as one set of position codes, up to a symmetry of the
   structure? Nothing in the training asks for it.
3. **A new context.** With the operators frozen, is a new context placed by fitting only its own table? How many
   updates does it take, and does it depend on how many contexts the operators were trained on?
4. **Untold facts.** When relations or rows are withheld for the new context, are they answered?

## Decisions taken at the go-ahead

Mine, not the user's; each can be reversed before or after the run.

1. **The code is split.** The single entity table is replaced by per-context tables. This is the deviation from
   the current components that the review listed as the user's decision 1.
2. **The context is told.** Every query names its context. Inferring the context is not attempted.
3. **This study stays on the copies fixture, with positions fitted, and defers the stream of generated
   instances.** The reading notes expect that fixed copies will not train a position code, and that the learned
   arm needs generated instances. Question 2 measures the first of these directly, at up to 64 copies. Question 3
   measures the cost of binding by fitting, which a stream of fresh instances would pay on every episode. Both
   are needed to design that stream, so they come first.
4. **Fresh seeds** 460–463. No checkpoint of the line is reused.

## Components

- **Kept from the line:** set codes as sums of member codes, the shared bank of K = 4 matrices, the membership
  loss with the detached mapping loss, Adam at 10⁻³, batch 64, sets of 0–8 sources, the gates of scaling v1.
- **Changed:** the entity table is one table of 86 codes per context. A query's candidates are the 86 entities of
  its context. Nothing else.
- **Not used:** per-relation calibrated thresholds, hard re-encoding, type gates. Chains are latent and read at
  threshold 0, as in scaling v1, so that the gates are the same.

## Setup

**World.** s contexts, each the base structure of [set operators v1](set-operators-v1.md) restricted to its seven
structural relations (`parent`, `child`, `owns`, `made-in`, `step`, `flip`, `near`): 86 entities, 184 facts and
170 rows (a row is one source entity under one relation). `likes` is left out: in the copies fixture it crosses
copies, and an arbitrary fact across contexts belongs to a fact memory that this study does not build.

**Split model.**

- Tables E_c ∈ ℝ^{86×d} for c = 1..s, bank B ∈ ℝ^{4×d×d} with mixing weights α, one bias β.
- A set S inside context c has the code Σ_{i∈S} E_c[i]. A hop is M_r applied to it. The score of candidate j of the
  same context is (M_r v)·E_c[j] + β.
- The mapping target is the code of the answer set in the same context, detached.
- In the terms of the review: the row index is the identity, the row is the position code, and the table is the
  memory of bindings for one context. The memory is an exact table here. Addressing it from a sensory code is not
  tested.

**Arms.**

| Arm | Tables | Candidates per query | Run |
|---|---|---|---|
| `flat` | one table of 86·s codes | all 86·s | s = 2, 4, 8 at d = 64; s = 8 at d = 256 and 384 |
| `split` | s tables of 86 codes | the context's 86 | s ∈ {1, 2, 4, 8, 16, 64} × d ∈ {24, 32, 48, 64, 96} |
| `told` (reference) | one table of 86 codes for every context | the context's 86 | not run: it is `split` at s = 1 |

- `flat` and `split` receive the same queries for the same s and seed. At s = 1 they are the same model (checked:
  equal loss on the same batch to 10⁻⁷).
- `told` gives every entity the position of its counterpart in the base structure. **[derived]** Its answers in
  every context are those of the s = 1 fit, so its dimension cannot depend on s. It is the upper bound, and a
  comparison only.
- Sampler: each query draws a structural relation, a context and a set of 0–8 sources of the relation's domain
  class in that context, all uniformly. A context is a whole copy, so every entity is covered as an input.

**Training.** 16,000 updates for s ≤ 8, the flat line's budget. 2,000·s updates for s = 16 and 64, which holds
each context's exposure at the s = 8 level (128,000 queries per context). Final state only.

**A new context (binding).** After each `split` fit at d = 64 and d = 96, a new table of 86 codes is initialised
at random and trained alone on queries about the new context. The bank, α, β and every other table are frozen.
9,000 updates, read at 250, 500, 1,000, 2,250, 4,500 and 9,000.

| Bind arm | Loss | Told |
|---|---|---|
| `bce/all` (main) | membership only | all 170 rows |
| `bce/converse` | membership only | `child` and `near` never told (124 rows told, 46 untold) |
| `bce/half` | membership only | each row told with probability ½, one fixed draw (82 told, 88 untold) |
| `base/all` | membership plus detached mapping | all 170 rows |

- Membership-only is the main arm because the detached mapping term blocks placement when operators are frozen
  ([mapping post hoc](set-new-entities-mapping-posthoc.md)). `base/all` repeats that check in the split space.
- A told row is complete: all of its answers are told. In `bce/half`, sets are drawn only from sources whose row
  under the drawn relation is told, so no untold answer is ever trained as a negative.
- Nothing about the old contexts can change, because nothing they use is trained. The runner asserts that the
  trained state is identical before and after binding. This is a check, not a finding.

## Evaluation

- **Gate.** Scaling v1's gate on the structural strata (single hops, held-out 2-hop types, 3- and 4-hop chains,
  order, identity, empty answers), applied to one context at a time through a one-context view of the model.
  For `split`, gate values are averaged over the evaluated contexts: all of them for s ≤ 8, eight evenly spaced
  ones above. `flat` is read by scaling v1's evaluation on the copies fixture.
- **d\*(s).** The smallest grid dimension from which every larger grid dimension passes on seed-mean values, as in
  scaling v1.
- **Nearest-position map.** For two tables, each row of the first is sent to its nearest row of the second by
  cosine. Reads: the share of the 184 facts that the map preserves, the share of distinct images, and the
  relative distance to the image. A random table against context 0 gives the chance level.
- **Snapped table.** The first table with every row replaced by its image in the second. It is read by the same
  gate. If two contexts hold one set of positions up to a symmetry, the snapped table answers like the original.
- **Rows.** Singleton single-hop queries for a list of rows: F1 over rows with an answer, and rejection for rows
  without one. Read for all rows, told rows and untold rows, on the fitted table and on the table snapped to
  trained context 0.

## Readings (fixed before the run)

Seeds 460–463. "Seed mean passes" follows scaling v1.

**A. Dimension.**
- `constant`: d\*(s) equals d\*(1) at every s.
- `within one grid step`: every d\*(s) is within one grid step of d\*(1).
- `grows`: d\*(64) is more than one grid step above d\*(1).
- `undefined`: some d\* is not defined on the grid.
- Reported beside it: `flat` and `split` at s = 8, d = 64.

**B. Shared positions**, at d = 64.
- A cell (s, seed) is *shared* if the snapped tables, averaged over the four snapped pairs, have edge F1 ≥ 0.95 and
  single-hop set F1 ≥ 0.95.
- `shared`: at least 3 of 4 seeds at every s ≥ 2. `shared at some scales`: at some s. `not shared`: at none.

**C. New context**, `bce/all` at d = 64, read at 2,250 and at 9,000 updates, for each s.
- `placed`: the new context passes the whole gate in at least 3 of 4 seeds.
- `single hops`: the four single-hop checks pass in at least 3 of 4 seeds.
- `not placed`: otherwise.
- The row for s = 8 is the review's ninth copy.

**D. Untold facts**, `bce/converse` and `bce/half` at d = 64 and 9,000 updates, for each s.
- `supplied`: untold-row F1 ≥ 0.90, and rejection ≥ 0.90 where untold rows without an answer exist, in at least
  3 of 4 seeds, on the fitted table.
- `supplied after snapping`: the same on the snapped table only.
- `not supplied`: neither.

Descriptive, with no threshold: the same reads at d = 96, per-relation untold F1, the placement curve over
updates, and the dependence of all of these on s.

## Expectations recorded before the run

All **[hypothesis]** unless marked.

- A: `constant`. **[derived]** A solution exists at the s = 1 dimension for every s: the s = 1 table copied into
  every context. Whether training finds it at one eighth of the per-context exposure is the empirical part.
- `flat` at s = 8, d = 64 fails (d/n = 0.09; scaling v1 reads single-hop F1 0.21 there with `likes`).
- B: uncertain. Shared operators leave a table free only up to maps that commute with all seven operators, so
  shared positions are plausible; nothing was run that shows it.
- C: `single hops` or `placed` at 9,000 updates; uncertain at 2,250. In the flat space, membership-only fold-in
  reached single-hop F1 0.98–0.99 at d = 384.
- `base/all`: not placed, as in new entities v1.
- D: `not supplied` on the fitted table, as in new entities v1. `supplied after snapping` if B is `shared`.

## Prior work

Reading notes with the search record (2026-11-13, thirteen queries): [split code prior work](split-code-prior-work.md).
No further search was made for this contract.

- **What each part is.**
  - The split is the factorization of the Tolman–Eichenbaum Machine **[read]**: operators per relation act on a
    structural code; a memory that is reset per environment binds it to identities. Decoding over one context's
    entities is that reset. This study is inspired by the model and is not a test of it: relations return sets,
    facts are told and not walked, and positions are fitted by gradient, not inferred by path integration.
  - Binding a new context by fitting its table with frozen operators is the line's own membership-only fold-in,
    applied in a private space.
  - Sending a code to its nearest stored position is the cleanup memory of vector-symbolic architectures
    **[familiar]**.
  - `told` on exact copies is the copy-factored tensor-product code of the [scaling draft](set-operators-scaling-v1.md)
    with the copy factor moved out of the operator space **[derived]**.
- **Predicted without running.** `told` is exact by construction. The flat code needs d in proportion to n
  **[read: local]**. Old answers cannot change when a context is bound **[derived]**.
- **Known failure modes, and what this design does about them.**
  - *Positions exchanged by a symmetry get no canonical label.* Each context is free to choose its own
    labelling. The nearest-position map is therefore tested for being a symmetry, not the identity.
  - *The core memorizes instances.* Not avoided: with exact copies, one table of 86 positions fits every
    context, so a pass cannot show a schema. See Limits.
  - *Sets that mix contexts lose their pairing.* Avoided by restriction: every set lies in one context.
  - *Slow training of the structural code* (the source reports up to 50,000 updates). Measured, not avoided.
- **Baselines and cheaper alternatives.**
  - *Message passing over the told facts* (NBFNet, ULTRA). Not run. On this world it is exact by construction on
    every told-fact read, since a told single hop is a lookup, and such models add inverse edges, which answers
    the withheld converses. This study therefore cannot separate the split code from message passing. The reads
    that could are untold facts that need more than a converse, on varied instances.
  - *Sparse traversal of the told facts*: about 3 operations per hop and 2 integers per fact, exact. Reported as
    the cost reference.
- **What this adds beyond prior work.** Nothing as a mechanism. It is the internal measurement of whether the
  line's operators and losses keep working when the copy factor is moved into a table per context, and of what
  binding by fitting costs.

## Computation

Measured in the smoke run and a timing loop on one thread (AMD Ryzen 5 3600, float32, CPU): a `split` update costs
about 3.0, 3.2, 4.0, 4.8 and 7.0 ms at d = 24, 32, 48, 64 and 96, including 1 ms of sampling, and does not depend
on s; a `flat` update at s = 8 costs 3.5, 7.1 and 13.2 ms at d = 64, 256 and 384; a full read of one context
costs 0.6 s and a flat read at s = 8 about 16 s.

| Item | Count |
|---|---|
| `split` fits | 6 scales × 5 dimensions × 4 seeds = 120, totalling 4,480,000 updates |
| `flat` fits | 5 cells × 4 seeds = 20, totalling 320,000 updates |
| Bind fits | 48 trained models × 4 arms = 192, totalling 1,728,000 updates on 86·d parameters |
| Full reads | about 1,750 one-context reads and 20 flat reads |
| Selection and tuning | none |

- **Estimate:** about 8 CPU hours; about 2 hours wall on 5 workers, one thread each.
- **Trainable parameters:** `split` 86·s·d + 4·d² + 33, from 4,401 (s = 1, d = 24) to 565,281 (s = 64, d = 96);
  `flat` up to 854,049 (s = 8, d = 384). Adam moments double the parameter bytes. Peak RSS about 0.3–0.5 GB per
  worker in the smoke run.
- **Orders, per update of batch b.** `split`: O(b·(d² + 86·d)) time, independent of s; storage O(86·s·d + K·d²).
  `flat`: O(b·(d² + 86·s·d)) time. A full read of one context is O(86²·d) per chain type, with dense fixture
  products up to O(86³).
- **Durability.** One record per fit, written atomically with its checkpoint; rerun the command to resume. The
  longest task is about 25 minutes (s = 64, d = 96, with its binds).
- **Smoke run** (`EV_SMOKE=1`, seed 460, 200 updates): mechanics only. Recomputed tasks reproduce the stored
  report byte for byte, and resumed tasks are read back.
- Timing goes to `-runtime.json`, apart from the deterministic results.

## Scaling

n entities in s contexts of n_c entities each, F facts, K bank matrices, d the code dimension, U binding updates
of batch b.

| Quantity | `flat` | `split` |
|---|---|---|
| Dimension needed | about 0.55 n **[read]** | set by one context **[to be measured]** |
| Persistent storage | n·d + K·d² = Θ(n²) | n·d + K·d² = Θ(n) at fixed d |
| One hop | d² + n·d = Θ(n²) | d² + n_c·d, independent of n |
| A new context | shared weights move, or old answers change with load | U·b·(d² + n_c·d); nothing old changes |

- **[derived]** At s = 64 and d = 64 the split model holds 368,673 parameters for 11,776 facts, 31 per fact. The
  flat law puts the flat dimension for 5,504 entities near 3,000, a bank of about 36 million parameters. That is
  an extrapolation, not a measurement.
- **What would not survive scale-up.**
  - *Binding by fitting.* 9,000 updates of 64 queries cost about 5·10⁹ multiply-adds for 184 facts. A binder that
    recognizes positions would have to replace it.
  - *One row of d numbers per entity*, against about 4 fact ends per entity in a sparse store.
  - *Decoding over a whole context.* Linear in the context's size, so contexts must stay small or be addressed.
  - *Told contexts, and no relation across contexts.*
  - *The dimension follows the largest structure*, about 0.55 of its entities if the flat law holds inside a
    context. A large single structure gains nothing from the split.

## Limits

- **Exact copies.** One table of 86 positions fits every context, so a pass shows that the copy factor can be
  moved into memory and found by training. It does not show that the operators hold a structure that extends to
  instances of other shapes. Varied generated instances are the next study's subject.
- **No inference beyond the structure's own rows.** The untold facts in reading D are rows of a structure the
  operators were trained on in other contexts.
- **`likes` is left out**, so the flat cells here are not the scaling report's cells. The comparison between arms
  is made inside this run.
- **Latent chains at threshold 0**, not the deployed hard re-encoding executor.
- **The memory is an exact table**, with the context and the row told.
- **Four seeds, one fixture.**
- **`split` at s = 16 and 64 has more updates than `flat` was given at any s**, at equal exposure per context.

## Outputs (planned)

`reports/set-split-code-v1.json.gz`, `-summary.json`, `-runtime.json`; states in `runs/set-split-code-v1/` (not
tracked); results in `docs/set-split-code-v1-results.md`.

```bash
EV_WORKERS=5 .venv/bin/python -m experiments.set_split_code
```
