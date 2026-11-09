# Set operator balanced exposure at grown8 v1: results

Run 2026-11-09 under the [frozen contract](set-operators-balanced-grown8-v1.md) (SHA-256 prefix `123ecea376c89e02`),
revision `6805037`, clean tree. All 4 new fits and all 12 reads completed within the 30-minute cap (793 s); none
was skipped. The original windows (scaling v1) and singleton coverage (grown8 coverage check) fits are reused, and
their checkpoint hashes match. Final checkpoints, no tuning. Reports:
`reports/set-operators-balanced-grown8-v1{.json.gz,-summary.json,-runtime.json}`.

A post hoc per-hop read across fixtures follows the contracted results. Its script is
`experiments/set_hop_posthoc.py` and its output `reports/set-operators-hop-posthoc.json`.

## What happened

**Outcome: gap persists, narrowly. Balanced exposure halves most of the top-level gap but not quite all of it, at
no cost elsewhere. The per-hop read finds a separate, broader failure at grown8 d = 256: the one-step upward hop
(`child`, person to parent) fails for everyone, in both fixture families. That hop is unaffected by any sampling.**

- **The intervention happened as specified.** Each uncovered person got 185–204 or more singleton appearances
  per people-domain relation (the per-fit minimum; floor 150, expectation 229). Other people's median fell from
  about 56 to 45–47. Counted targets match the trainer's count in all 4 fits.
- **The gap** (other people's non-empty F1 minus the uncovered people's, pooled) was 0.62 under the original
  windows, 0.53 under `cover` and **0.30** under `balanced`. Per seed under `balanced` it was 0.27–0.38.

  | Group | Non-empty F1: orig → cover → balanced |
  |---|---|
  | uncovered | 0.08 → 0.14 → **0.38** |
  | window root | 0.50 → 0.53 → 0.66 |
  | other | 0.69 → 0.67 → 0.68 |

  The uncovered empty-answer failure is 0.04 under `balanced`, within the 0.05 bound.
- **Classification.** "Gap narrowed" needed a gap of at most half of `cover`'s, which is 0.265. The pooled 0.303
  misses that, so the rule gives **gap persists**. One seed (0.267) is at the bound, and the other three are above
  it.
- **No cost elsewhere.** Other people's F1 rose by 0.009, and no gate value fell by more than 0.02. The cost flag
  is not raised.
- **The gate is unchanged.** It passes in 0 of 4 seeds under all three samplings, on the same checks: single-hop,
  edge, held-out 2-hop and length-4 trained-adjacent F1. One `balanced` seed clears length-4. All seeds were still
  improving.
- **Which hops fail** (measure 3, length 1, by relation; people with a non-empty answer):

  | Relation | Other people (all samplings) | Uncovered people: orig → cover → balanced |
  |---|---|---|
  | `parent` (down, to 2 children) | 0.997–0.999 | 0 → 0 → 0.41 |
  | `child` (up, to the parent) | **0.21–0.26** | 0 → 0 → 0 |
  | `owns` | 1.00 | (none: no uncovered person is a leaf) |

  Balanced exposure partly repairs the uncovered people's downward hop. Their upward hop stays at 0, and so does
  everyone else's, at about a quarter.

## The upward hop across fixtures (post hoc, descriptive)

One-step F1 over all people starts with a non-empty answer. These are existing checkpoints, 4 seeds each, with
hashes verified.

| Fixture, d, sampling | Gate passes | `parent` (down) | `child` (up) | `owns` |
|---|---|---|---|---|
| base, 64, orig | 4/4 | 1.00 | 1.00 | 1.00 |
| grown2, 128, orig | 1/4 | 0.93 | 1.00 | 1.00 |
| grown2, 128, cover | 4/4 | 1.00 | 1.00 | 1.00 |
| grown4, 256, orig | 4/4 | 0.90 | 0.97 | 1.00 |
| **copies8, 256, orig** | 0/4 | 1.00 | **0.22** | 1.00 |
| copies8, 384, orig | 4/4 | 1.00 | 0.95 | 1.00 |
| grown8, 384, orig | 4/4 | 0.89 | 0.90 | 1.00 |

- At s = 8 and d = 256 the upward hop fails in **both families**. copies8 has no coverage gap, since its windows
  are whole copies.
- At d = 384 the upward hop reaches 0.90–0.95 in both families, and the gate passes.
- At smaller scales it is 0.97–1.00.

So the failure on the low side of the s = 8 bracket coincides with the upward hop. The upward hop maps two children
to one shared parent; the downward hop maps one parent to its two children. Why the upward hop is the one that
gives way is not measured here.

The `parent` values below 1 at grown2 orig, grown4 and grown8 d = 384 come from starts in uncovered people under the
original windows, which this read pools in.

## Coverage and gate (pooled over 4 seeds)

| | orig | cover | balanced |
|---|---|---|---|
| Gap (other − uncovered non-empty F1) | 0.62 | 0.53 | **0.30** |
| Uncovered: empty-answer failure | 0.060 | 0.035 | 0.040 |
| Uncovered: non-empty F1 by length 1 / 2 / 3 / 4 | 0.00 / 0.19 / 0.00 / 0.09 | 0.00 / 0.19 / 0.08 / 0.18 | 0.22 / 0.36 / 0.43 / 0.38 |
| Window root: non-empty F1 | 0.50 | 0.53 | 0.66 |
| Other: non-empty F1 by length 1 / 2 / 3 / 4 | 0.63 / 0.69 / 0.71 / 0.69 | 0.60 / 0.65 / 0.67 / 0.69 | 0.62 / 0.66 / 0.69 / 0.70 |
| Gate: single-hop / edge / held-out 2-hop / L4 trained-adjacent F1 | 0.93 / 0.88 / 0.84 / 0.71 | 0.93 / 0.87 / 0.82 / 0.72 | 0.93 / 0.88 / 0.83 / 0.72 |
| Gate passes; seeds still improving | 0; 4 | 0; 4 | 0; 4 |

## Predictions against outcomes

| Prediction | Outcome |
|---|---|
| [derived] about 229 singleton appearances per uncovered person, about 46 per other person | Held: per-fit minimum 185–204, others' median 45–47 |
| Uncovered non-empty F1 rises well above `cover`'s 0.14 | Held: 0.38 |
| The gate still fails on the shared F1 checks | Held: 0 of 4 seeds |
| Other people's F1 changes little | Held: +0.009 |

## Computation

Measured; nondeterministic.

- **Wall time:** 793 s for the run on 4 single-threaded workers, against the 30-minute cap.
  - The 4 fits took 685–706 s each: training 444–503 s and evaluation 201–239 s, at 70–72 ms per update including
    gate probes.
  - The 12 reads took 74 s.
- **Measurement conditions (corrected 2026-11-09):** an earlier version of this note blamed other load on the
  machine. The load was the run's own. The runner imports numpy before `set_scaling` sets its one-thread limit for
  the math library (OpenBLAS), so each worker ran 12 OpenBLAS threads on 12 cores. Torch training stayed
  single-threaded. Per-update times are therefore about three times scaling v1's (21–23 ms) and are not
  comparable. Results are unaffected: a single-threaded re-evaluation of the seed-450 `cover` checkpoint
  reproduces every recorded gate value exactly.
- **Post hoc read:** 28 checkpoints in 30 s.
- **Peak memory:** largest peak RSS 473 MiB.
- **Tuning:** none.

## Limits

- One point (grown8, d = 256, 16,000 updates, standard loss). All fits were still improving.
- The balancing used the known uncovered set. It tests exposure, not a general sampler.
- The upward-hop finding is post hoc and descriptive. It shows where the s = 8 d = 256 failure sits, not why.
- The uncovered people's upward hop starts mostly at roots and near-root levels. Their failure there cannot be
  separated from everyone's upward-hop failure at this d.

## Next step

The user's decision. The contract points to locating which individual hops fail before more compute. The reads do
that: at s = 8 and d = 256 the failing hop is the upward one, for everyone and in both families. That is a separate
question from coverage, which balanced exposure partly addresses.
