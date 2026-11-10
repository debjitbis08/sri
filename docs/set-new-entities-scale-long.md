# `full-normfix` to 20,000 updates (follow-up)

2026-11-10. This follows up the [scale, norm-decoder and weak-mapping check](set-new-entities-scale.md), as the user
asked. It is a descriptive diagnostic, not a frozen contract; outcome labels are new entities v1's. The plan below was
fixed before the run, and results are added after it.

## Question

Under `full-normfix`, P1 rose from 0.78–0.92 at 2,250 updates to 0.86–0.99 at 9,000, with `child` the remaining gap.
Does that gap close with more optimization alone, with the norm targets unchanged and no per-entity information?

## Runs

- **The same three arms**, run unchanged: `full-normfix` (detached), `full-normfix-attached` and `full-normfix-warm`
  (from v1's bce codes). Every arm keeps its original init and query streams, its class-median norm targets and its
  loss.
- **Seeds 450–453, 20,000 updates**, with snapshots at 2,250, 9,000 (if the arm had one), 12,000, 16,000 and 20,000.
- **Rerun, not resumed:** each fit is rerun from step 0, because Adam's state was not saved. This makes the run a
  continuation of the same trajectories, and the 2,250 and 9,000 snapshots are checked to be bit-identical to the
  saved codes.

## Reads

- v1's `evaluate` at every snapshot: P1, P2, T, C′, R and J (attached).
- Single-start margins and the loss value, as in the scale doc.

## Class assistance

The norm hold gives each new entity's class to the fit. Placement reads already use oracle types, so they are
unaffected in kind. T in these arms is **class-assisted** type transfer and is reported as such.

## What would count

- **The gap closes with optimization:** P1 passes in ≥ 3 of 4 seeds at 20,000 updates, with `child` true pairs
  above τ ≥ 0.95.
- **Plateau:** P1 and `child` change by less than 0.02 from 12,000 to 20,000 while still short. More optimization
  would then not close the gap at this norm target.
- Anything in between is reported as a trend.

## Computation

- 12 fits of 20,000 updates at 15–21 ms per update: about 12 × 380 s ≈ 76 CPU minutes, on 5 workers.
- Evaluation of 4–5 snapshots per fit at about 8 s each.
- Codes go in `runs/` (ignored by git), with hashes in the report. Costs go in
  `reports/set-new-entities-scale-long-runtime.json`.

## Results

Run 2026-11-10: 12 fits, 1,233 s wall on 5 workers. Report `reports/set-new-entities-scale-long.json.gz`.
- **Reproduction:** every rerun 2,250 and 9,000 snapshot is bit-identical to the saved codes (`torch.equal`, 20/20
  checks).
- **Assistance:** placement reads use oracle types, and T here is class-assisted (see above).
- **Runtime:** the runtime file's `doc_sha256_at_run` is this doc before this section was added.

### Headline

**From a random start, the gap does not close with optimization.** `full-normfix` plateaus by 12,000 updates:
- P1 changes by at most 0.015 per seed from 12,000 to 20,000;
- `child` drifts down in 2 seeds of the detached world and in the attached world.

So more optimization at this norm target does not repair it from a random start.

**From the bce codes, the same loss reaches "placed, with interference".** `full-normfix-warm` passes P1 in 4 of 4
seeds from 12,000 updates on, and P2 in 4 of 4 by 16,000. Its class-assisted T passes in 3 of 4 seeds. R fails
narrowly (1.0–1.6% against ≤ 1%).

The remaining gap therefore depends on where the fit starts, not on the update budget.

### P1 per seed (450, 451, 452, 453)

| Arm | 2,250 | 9,000 | 12,000 | 16,000 | 20,000 |
|---|---|---|---|---|---|
| `full-normfix` | .908 .785 .925 .849 | .979 .857 .992 .924 | .983 .853 .992 .922 | .979 .847 .991 .912 | .981 .841 .992 .907 |
| `full-normfix-attached` | .858 .833 .858 .847 | .908 .912 .922 .892 | .908 .909 .908 .902 | .908 .881 .897 .909 | .896 .893 .882 .903 |
| `full-normfix-warm` | .975 .967 .978 .924 | — | .987 .993 .990 .989 | .989 .988 .990 .989 | .989 .985 .990 .989 |

### `child` true pairs above τ per seed

| Arm | 2,250 | 9,000 | 12,000 | 16,000 | 20,000 |
|---|---|---|---|---|---|
| `full-normfix` | .11 0 .29 0 | .93 .79 1.0 .71 | .96 .75 1.0 .71 | .93 .71 1.0 .64 | .93 .61 1.0 .68 |
| `full-normfix-attached` | 0 0 .04 0 | .46 .61 .57 .32 | .46 .61 .43 .43 | .50 .39 .39 .46 | .32 .46 .29 .39 |
| `full-normfix-warm` | .82 .71 .82 .50 | — | .93 1.0 .96 1.0 | .96 .96 .96 1.0 | .96 .96 .96 1.0 |

### Other reads at 20,000

| Read | `full-normfix` | attached | warm |
|---|---|---|---|
| P2 chain F1 | 0.87–0.98 | 0.83–0.88 | 0.96–0.98 |
| T false meaningless (class-assisted) | 0.00–0.09 | 0.00–0.07 | 0.00–0.05 |
| T pass | 1/4 | 1/4 | 3/4 |
| R changed (oracle) | 0.012–0.036 | 0.025–0.032 | 0.010–0.015 |
| `child` projection gain | 0.75–0.82 | 0.71–0.76 | 0.79–0.82 |
| Mapping loss, new-copy queries | 0.021–0.023 | 0.026–0.028 | 0.021–0.022 |
| J hop / chain | — | 0.94–0.97 / 0.93–0.99 | — |
| Outcome | not placed | not placed | **placed, with interference** |

C′ passes nowhere.

### Findings

1. **The plateau criterion is met, and `child` gets worse rather than staying flat.**
   - From 12,000 to 20,000 updates, P1 moves by ≤ 0.015 per seed in the detached and attached worlds.
   - `child` falls in seed 451 (0.75 → 0.61) and in the attached world (0.43–0.61 → 0.29–0.46).
   - The mapping loss keeps creeping down (0.022 → 0.021): the fit keeps improving the mapping while `child`
     placement erodes.
2. **Two endpoints, chosen by the start.**
   - The random-start and bce-start fits use the same loss and the same norm targets, and are read at the same
     total of 20,000 updates.
   - The warm fit has 2,250 BCE updates before that, so 22,250 in all.
   - The warm fit ends at P1 0.985–0.990 and `child` 0.96–1.00, while the random-start fit ends at 0.84–0.99 and
     0.61–1.00 with two seeds stuck.
   - The `child` projection gain is about the same at both endpoints (0.75–0.82 against 0.79–0.82). The difference is
     in which pairs clear τ, not in average gain.
3. **A two-stage fit gives the best result in this line.** BCE first, then the undetached mapping with norms held,
   places the copy (P1 4/4, P2 4/4) and types it, class-assisted (T 3/4).
   - It stops at "placed, with interference": retention is the failing criterion (1.0–1.6% of unaffected old
     queries change).
   - C′ (typed integration) does not pass.
4. **Retention does not improve with longer fitting.** R stays at 1.0–3.6% across snapshots in every arm.

### What this means

- The remaining placement gap of `full-normfix` from a random start is not an optimization budget problem. At these
  norm targets, the random-start fits settle where `child` is partly below τ, and further updates do not move them
  out.
- Starting from BCE-placed codes avoids it. The schedule needs no per-entity information: the BCE stage uses the
  same told facts, and the norm targets are class medians.
- **Assistance stays explicit:** the two-stage result uses oracle types for placement reads and the class-median
  norm hold (class identity) in fitting. Its T result is class-assisted type transfer.

### Open (the user's choice)

1. **Retention**, now the first failing criterion for the two-stage fit: targeted old-answer negatives or more
   replay.
2. **Remove the class assistance:** for example, one global norm target, or a norm target the fit infers from the
   response profile. This would test whether T survives without the given classes.
3. **C′ (typed integration),** which fails everywhere; it has not been diagnosed yet.

### Computation

- 1,233 s wall on 5 workers; 5,208 worker CPU seconds; peak RSS 0.77 GB per worker.
- 15–21 ms per update.
- The rerun repeats 2,250–9,000 updates already computed in the scale run (about 2,000 CPU seconds of it), the
  price of not having saved optimizer state.
- No selection.
