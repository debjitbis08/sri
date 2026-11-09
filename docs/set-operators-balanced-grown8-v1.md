# Set operator balanced exposure at grown8 v1 (contract)

2026-11-09. **Frozen 2026-11-09**; changes after this point go in the results doc as deviations. Built from the external [proposal](set-operators-balanced-grown8-v1-proposal.md)
after the [grown8 coverage check](set-operators-coverage-grown8-v1-results.md). Results will go in
`docs/set-operators-balanced-grown8-v1-results.md`.

## Background

At grown8 (n = 702), d = 256, 16,000 updates and the standard loss, the 14 people in tree levels 0–2 never appear
as training inputs under the original windows. The two samplings run so far gave each of them:

| | Original windows | Singleton coverage (`cover`) | grown2 `cover` (repaired) |
|---|---|---|---|
| Singleton appearances per person per people-domain relation | 0 | about 56 (minimum 37) | about 229 |
| Empty-answer failure, uncovered people | 0.060 | 0.035 | 0.009 |
| Non-empty F1, uncovered people | 0.08 | 0.14 | 1.00 |
| Non-empty F1, other people | 0.69 | 0.67 | 0.93 |

At grown2 the repair came with about 229 appearances. At grown8, `cover` spreads the same number of singleton
examples over 254 people instead of 62.

Both samplings also fail the same gate checks: single-hop, edge, held-out 2-hop and length-4 trained-adjacent F1.
All 4 seeds were still improving under both.

## Question

At the same total budget, does giving the 14 uncovered people grown2's exposure (about 229 singleton appearances
per relation) close their gap with the other people? Does it cost the other people anything?

## Change under test

**Balanced singleton sampling** (`balanced`). It is `cover`, with one change for a size-1 set whose domain class
is people: with probability q = 0.18 the member is drawn uniformly from the 14 uncovered people, and otherwise
uniformly from all 254. All other examples are unchanged: sizes 0 and 2–8, other classes, the relation mix, the
set-size distribution, the number of updates and the batch.

There are 16,000 · 64 / (8 · 9) ≈ 14,222 singleton examples per relation. With q = 0.18:

| Group | `cover` | `balanced` |
|---|---|---|
| Each uncovered person | ≈ 56 | ≈ 14,222 · (0.18/14 + 0.82/254) ≈ **229** |
| Each other person | ≈ 56 | ≈ 46 (singletons only; their appearances in larger sets are unchanged) |

The total number of examples, singletons and updates is the same as in the completed runs. Only the singletons are
reallocated.

The set to balance toward is known from the window design. That makes this a test of exposure, not a general
sampler. A general method would balance by measured input frequency; see Scaling.

## Conditions

grown8, d = 256, 16,000 updates, standard loss, `bank-set-map-linear`, seeds 450–453.

| Sampling | Fits |
|---|---|
| original windows (`orig`) | reused: scaling v1 group A |
| singleton coverage (`cover`) | reused: grown8 coverage check |
| balanced singletons (`balanced`) | **4 new fits** |

Reused checkpoints are verified against their recorded hashes.

## Measures

1. **The original gate, unchanged.** Seed mean, per-seed pass and failing checks, values, and still-improving
   status.
2. **Coverage reads, as the grown8 coverage check.** Empty-answer failure and non-empty F1 by start group:
   - uncovered: levels 0–2, 14 people;
   - window root: level 3, 16 people;
   - other: 224 people.
3. **Added, descriptive: by-length and by-hop reads.**
   - Non-empty F1 per start group at each chain length 1–4.
   - At length 1, per relation (parent, child, owns).

   Taken for all three samplings, so a persisting gap can be traced to individual hops.
4. **Training appearances** per entity and relation, singleton and larger, counted during training.

## Predictions

**[hypothesis]** unless tagged.

- **[derived]** `balanced` gives each uncovered person about 229 singleton appearances per people-domain relation,
  and each other person about 46.
- The uncovered non-empty F1 rises well above `cover`'s 0.14. Whether it reaches the other people's level is open:
  grown2's repair also had a smaller world around it.
- The gate still fails on the shared F1 checks.
- Other people's non-empty F1 changes little: their singletons fall by about 18%, and larger sets are unchanged.

## Decision rule

**Validity.**

- A reused checkpoint whose hash differs from its record is not read.
- If any uncovered person gets fewer than 150 singleton appearances for any people-domain relation, the
  intervention did not happen as specified and nothing is read. (The expectation is about 229.)

**Gap**, here, means the other people's non-empty F1 minus the uncovered people's, pooled over seeds. Under `cover`
it is about 0.53.

| Outcome | Condition | Stated as |
|---|---|---|
| **Gap closed** | Uncovered non-empty F1 within 0.05 of "other", and uncovered empty-answer failure ≤ 0.05, under `balanced` | `cover` becomes too dilute as the world grows. Balanced exposure repairs the top-level gap at this budget |
| **Gap narrowed** | Not closed, but the gap is at most half of `cover`'s | Exposure matters, but grown2's exposure is not enough here |
| **Gap persists** | Otherwise | Matching grown2's exposure is insufficient. The next step is to locate which individual hops fail (measure 3) before more compute |

**Cost elsewhere**, reported with any outcome, against `cover` at the same seeds. It is flagged if either of these
holds:

- the other people's non-empty F1 falls by more than 0.02;
- any gate check's seed-mean value falls by more than 0.02.

**Gate**, reported separately. If the gap closes and the gate still fails, the coverage problem is separated from
the broader training problem at this point.

Per-seed values are reported throughout. A result carried by one seed is stated as such.

**Scope.** One point: grown8, d = 256, 16,000 updates. It does not give a bracket or a growth interval, and does
not address the shared F1 failure beyond reporting it. Any follow-up is the user's decision.

## Prior work

As the [coverage repair](set-operators-coverage-v1.md#prior-work) (Land and Bartolo 2024 on under-trained inputs
with tied embeddings; long-tail entities in graph embedding). No new search.

**[familiar]** Re-sampling rare classes or items toward balance (class-balanced or square-root sampling in
long-tailed recognition) is the standard remedy, with the known cost that frequent items are seen less. The cost
read above measures that cost here.

## Scaling

- With a fixed budget, balancing toward a set of size u takes a share u · E / (budget per relation) of singletons
  from everyone else, where E is the target exposure per person. Here that is 14 · 229 / 14,222 ≈ 0.23 of the
  singletons, counting the uniform share the uncovered people already had.
- At grown8 that is affordable. With more under-covered entities, the target exposure would need more updates or
  coverage at every set size.
- A general sampler would balance by running input counts rather than a known set. That is not tested here.

## Computation contract

**Theoretical costs:** as the grown8 coverage check, O(B·(d² + n·d)) per update. Reads on 12 checkpoints, with no
replay: the appearances of `orig` and `cover` are already recorded.

**Expected time.** grown8 d = 256 fits took 344–384 s each on an otherwise idle machine (scaling v1), and 640–700 s
under other load (coverage check). Four fits in parallel take about 6–12 minutes, and reads a few more.

**Hard cap: 30 minutes of wall time.** After the cap no new fit starts, finished fits are kept as durable records,
and any unfinished part is reported as incomplete.

Measured timing goes to `reports/set-operators-balanced-grown8-v1-runtime.json`. No tuning.

## Runner and commands

`experiments/set_balanced_grown8.py` imports `experiments/set_coverage.py` and
`experiments/set_coverage_grown8.py`. It adds the `balanced` sampler, the by-length and by-hop reads, and this
contract's classification.

```
EV_WORKERS=4 .venv/bin/python -m experiments.set_balanced_grown8
EV_SMOKE=1 EV_WORKERS=2 .venv/bin/python -m experiments.set_balanced_grown8   # 200 updates, seed 450
```

Reports: `reports/set-operators-balanced-grown8-v1{.json.gz,-summary.json,-runtime.json}`.
