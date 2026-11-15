# Split code pressure v1: is the pressure for common relations missing? (contract)

2026-11-15. Frozen when committed with `experiments/set_split_pressure.py`. Follows
[split code v1](set-split-code-v1-results.md) and the [reads of its saved states](set-split-code-states-posthoc.md).

The user's direction (2026-11-15): "further experiments must test if we are missing the required pressure needed
to learn the common relations. This was achieved using sparse readers originally." The user then said to go with
my decisions. They are listed under [Decisions](#decisions) and can be reversed.

## Background

- **[read]** In the sparse-reader studies, transfer of a relation to a withheld sense came from a shared reader
  that saw few coordinates and was periodically rewired (RigL). Taps → withheld Chinese: dense 0.13, fixed random
  sparse 0.12, RigL 0.66. Dense readers reset at the same rate gained nothing
  ([analysis](fan-in-memory-analysis.md), [reset results](fan-in-pilot-v1-reset-results.md)).
- **[read]** Split code v1 has none of this. The shared operator bank is dense and never disturbed, each
  context's table is free and permanent, and every context was taught every relation, so transfer was read only
  afterwards on a frozen system.
- **[read]** The saved-state reads: more contexts press the operators towards the converse (a withheld `child`
  ranked first in 8 of 8 states at 64 contexts), and nothing presses the tables towards one arrangement (an
  operator refitted from one context's table reads another at 0.01–0.21).

## Questions

1. **Transfer inside training.** When `child` and `near` are taught in some contexts and never in others, are
   they answered in the others?
2. **Does pressure on the shared operators raise that transfer?** The operators are the analogue of the reader:
   shared by all contexts, dense, never disturbed.
3. **Does pressure on the tables raise it?** The tables are the free memory.
4. **Do the tables come closer to one arrangement under either pressure?**
5. **What does the pressure cost** in taught accuracy?

## Decisions

Mine, at the user's "go with your decisions".

1. **The operators are treated as the reader.** Fan-in is limited on the rows of the bank matrices.
2. **The table arm is a reset, not a graded decay.** One context's table is re-initialised at a time. It is the
   strongest form of limited memory and the regime of the Tolman–Eichenbaum Machine. Graded decay is not run.
3. **One dimension, d = 96, and 8 contexts.** At d = 96 a code with one coordinate per entity exists (86 entities),
   so narrow operators are not excluded by counting. The dimension is not varied.
4. **Exact copies, context told, 16,000 updates, fresh seeds 464–467.**
5. **The message-passing baseline is again not included.** The question here is which pressure acts on the
   existing components. The baseline is still owed before the line is compared with anything outside it.

## Setup

**World and model.** As split code v1: the base structure's seven relations (`likes` left out), one table of 86
codes per context, one bank of K = 4 matrices mixed into the relation operators, membership loss plus detached
mapping loss, Adam at 10⁻³, batch 64, sets of 0–8 sources, candidates are the context's own 86 entities.

**Contexts.** Eight. Contexts 0–3 (*taught*) are trained on all seven relations. Contexts 4–7 (*withheld*) are
trained on `parent`, `owns`, `made-in`, `step` and `flip`, and never on `child` or `near`. A query draws a
context uniformly, then a relation uniformly among those taught in it.

**Arms.** One element changed from `dense` in each.

| Arm | Bank | Disturbance |
|---|---|---|
| `dense` | every row reads all 96 coordinates | none. No pressure; equals split code v1's model at the same seed |
| `fixed4`, `fixed16` | every row of every bank matrix reads 4 or 16 fixed random coordinates | none |
| `moved4`, `moved16` | the same fan-in | every 100 updates until update 12,000, each row drops its smallest-magnitude live connections and opens as many closed ones where the dense gradient is largest (RigL). Share dropped: 0.3 falling to 0 on a cosine. Changed entries restart at zero with Adam moments cleared |
| `dense-reset` | dense | the same schedule and the same rule for which entries are zeroed, with no fan-in limit and nothing opened |
| `table-reset` | dense | every 500 updates from 2,000 to 12,000 one context's table is re-initialised, in rotation (21 resets), with its Adam moments cleared |

- Masked bank entries are initialised at the dense scale times √(96 / fan-in), so rows start at the dense norm.
- A relation's operator mixes four bank matrices, so one of its rows reads at most 16 (fan-in 4) or 64 (fan-in
  16) coordinates.
- All arms of a seed share the table initialisation and the query stream.
- 7 arms × 4 seeds = 28 fits of 16,000 updates.

## Reads

All after training, with no fitting.

- **Transfer.** Singleton `child` and `near` queries on contexts 4–7, scored over the context:
  - *ranked first*: every true answer scores above every other entity;
  - F1 at the trained threshold;
  - *calibrated F1*: F1 at the threshold that is best for the same relation on contexts 0–3. No answer from
    contexts 4–7 is used.
  The same reads on contexts 0–3 are the taught reference.
- **Tables** (contexts 0–3): an operator per relation refitted in closed form from context 0's table and read on
  contexts 2 and 3; Gram agreement between tables against a within-class shuffle; participation ratio of one
  table and of the stack; mean number of coordinates a code uses.
- **Taught accuracy.** Single-hop F1 on the told rows at the trained threshold; the deployed executor (calibrated
  thresholds, re-encoding) on contexts 0–3.
- **Converse.** Agreement of `child`'s scores with the transpose of `parent`'s, on taught and on withheld tables.

## Readings, fixed before the run

"Seeds" means at least 3 of 4.

| Reading | Rule |
|---|---|
| `fits` | taught single-hop F1 on contexts 0–3 ≥ 0.95 in seeds. An arm that does not fit is reported, and its transfer is not read as an effect of pressure |
| `transfer ranked` | withheld `child` ranked first ≥ 0.95 in seeds |
| `transfer answered` | withheld `child` calibrated F1 ≥ 0.90 in seeds |
| `near ranked` | withheld `near` ranked first ≥ 0.95 in seeds |
| `one arrangement` | refit from one context reads another at ≥ 0.90 in seeds |
| `above dense` (ranking, answer, tables) | the arm's seed mean exceeds `dense`'s by ≥ 0.10 and the arm is higher in seeds, paired by seed |

**The question is answered "pressure was missing"** if a pressure arm that fits is above `dense` on ranking or
answer. It is answered "not this pressure" for an arm that fits and is not above `dense`. An arm that does not
fit leaves its pressure untested at this dimension.

**Expectations**, all **[hypothesis]**:

- `dense`: ranking partly (the saved-state reads gave 0.71–1.00 at 8 contexts, there with eight contexts
  teaching `child` and a table bound afterwards); `near` returns the `step` neighbour only; tables not one
  arrangement (0.02 at s = 8, d = 96).
- `fixed4`: does not fit. `fixed16`: uncertain.
- `moved`: uncertain. This is the arm the question is about.
- `dense-reset`: as `dense`, as in the reader studies.
- `table-reset`: tables no closer; converse agreement at least `dense`'s.

## Prior work

Searches on 2026-11-15 (three, standard): sparse and block-structured relation matrices in knowledge-graph
embedding; RigL's schedule; memory reset and mechanism sparsity. Shared entries are in [prior work](prior-work.md)
under "Fan-in pressure" and in [split code prior work](split-code-prior-work.md).

- **Method names.** The moved arms are dynamic sparse training by magnitude drop and gradient growth, RigL
  ([Evci et al. 2020](https://arxiv.org/abs/1911.11134)) **[abstract and search summary]**, with this project's
  earlier settings (interval 100, initial share 0.3, cosine, end at 75%; `experiments/fan_in_pilot.py`)
  **[read: local]**. The fixed arms are static random sparse training. `table-reset` is a weak form of the
  per-environment memory reset of the Tolman–Eichenbaum Machine **[read, in split code prior work]**: one table
  at a time, refitted by gradient and not written in one step.
- **Structured relation operators exist as a way to save parameters**: block-diagonal orthogonal
  ([Zhu and Shimodaira 2024](https://arxiv.org/abs/2401.05967)), block-circulant
  ([BlockHolE, 2019](https://arxiv.org/abs/1909.01567)), diagonal (DistMult, ComplEx) **[search summary]**. None
  found that uses operator sparsity to make entity codes agree across graphs. That is a statement about three
  searches.
- **[familiar]** Sparse mechanisms as a route to identifying latent factors up to permutation (mechanism
  sparsity; Lachapelle et al. 2022). Not read. It is the nearest stated reason to expect narrow operators to
  favour axis-aligned, shared codes.
- **What is predicted without a run.**
  - **[derived]** A dense bank contains every sparse one. Any difference is in what training finds.
  - **[derived]** With one coordinate per entity, every relation of the structure needs at most 4 inputs per
    operator row (`made-in`), so fan-in 4 per bank row is not excluded at d = 96. With fixed random masks the
    entries a code needs must happen to be open, which random masks at 4% density make unlikely.
  - **[read: local]** Fixed random sparsity alone gave no transfer in the reader studies.
  - **[read: local]** Code resets during training gave no gain in the flat space, with most resets before
    convergence ([extensible base v1](set-extensible-base-v1-results.md)). Here the first reset is at update
    2,000 and the base is not converged then either; resets continue to 12,000.
- **Known failure modes.** Loss of taught accuracy and collapse under narrow readers (reader studies); rows with
  no useful input; a fit too poor for transfer to be read. The `fits` reading and the taught reference meet the
  last. Collapse is read from the participation ratios.
- **Baselines.** `dense` is the no-pressure arm. `dense-reset` separates erasure from the fan-in limit. `fixed`
  separates the limit from the movement.
- **Adds beyond prior work.** Nothing as a mechanism. It is the project's own reader result asked of the
  operators.

## Scaling

- **Storage.** Tables: contexts × 86 × d (66,048 here). Bank: K·d² = 36,864 dense; K·d·fan-in live entries when
  sparse (1,536 or 6,144), plus a mask of K·d² bits.
- **Work per hop [derived, not measured].** Dense d² = 9,216 multiply-adds; sparse at most d × 4·fan-in = 1,536
  or 6,144, if executed sparsely. In this run masks are applied to dense matrices, so no speed is measured.
- **If narrow operators need about one coordinate per entity of a context**, d grows with the size of a context
  and not with the number of contexts, and work per hop grows linearly in it. Whether they do is what the
  `coordinates per code` read looks at.

## Limits known before the run

- One dimension, one number of contexts, one fixture of exact copies, four seeds.
- Half the contexts teach the withheld relations. The share is not varied.
- The executor's gate is not recomputed; taught accuracy is read by families.
- Fan-in limits the bank's rows, not the decoder, which still reads the whole code.
- `table-reset` leaves 4,000 updates after the last reset; a context reset late may be under-fitted at the read.

## Computation

- **Per update:** 64 queries × (d² + 86·d) multiply-adds forward, the same order backward; the masked arms cost
  the same plus a mask product. The moved arms add two top-k passes over K·d² entries every 100 updates.
- **Estimate from the smoke run** (14 ms per update at d = 96 with six workers): 28 fits × 16,000 updates is
  about 1.8–2.5 CPU hours, 15–20 minutes wall on ten workers. Reads: about 2 s per fit.
- **Stored:** one state per fit (about 420 KB), reports, runtime JSON. No training examples are kept.
- Runtime is written to `reports/set-split-pressure-v1-runtime.json`, separately from the results.

## Smoke check

`EV_SMOKE=1` (seed 464, 400 updates): the `dense` arm's initial state equals split code v1's model at the same
seed; masked rows keep their fan-in exactly after moving and are zero off the mask; a rerun resumes every
finished task.

## Reproduce

```bash
EV_WORKERS=10 .venv/bin/python -m experiments.set_split_pressure      # rerun to resume
```
