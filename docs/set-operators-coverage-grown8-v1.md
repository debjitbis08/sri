# Set operator coverage check at grown8 v1 (contract)

2026-11-09. **Frozen 2026-11-09**; changes after this point go in the results doc as deviations. Built from the external [proposal](set-operators-coverage-grown8-v1-proposal.md)
after the [coverage repair v1 results](set-operators-coverage-v1-results.md). Results will go in
`docs/set-operators-coverage-grown8-v1-results.md`.

## Background

- In coverage repair v1, drawing size-1 training sets from the whole class (`cover`) repaired grown2 at d = 128 in
  4 of 4 seeds.
- Scaling v1's largest grown bracket is (256, 384] at grown8 (n = 702). It was measured with the windowed-sampling
  gap in place: levels 0–2 of each tree, 14 people, never appear as training inputs.
- The original grown8 d = 256 fits (16,000 updates, standard loss) fail differently from grown2. Every
  empty-rejection check passes (0.99–1.00). The failing checks are F1, and all 4 seeds were still improving:

  | Check (threshold) | Seed-mean value |
  |---|---|
  | single-hop set F1 (0.95) | 0.93 |
  | edge F1 (0.95) | 0.88 |
  | held-out 2-hop F1 (0.90) | 0.84 |
  | length-4 trained-adjacent F1 (0.80) | 0.71 |

  scaling v1's post hoc read put the uncovered empty-answer failure there at 0.06 and the window-root failure at
  0.03, against 0.001 elsewhere.
- At grown8, `cover` gives about 16,000 · 64 / (8 · 9 · 254) ≈ 56 singleton appearances per person per
  people-domain relation. At grown2 it was about 220.

## Question

Does singleton coverage move the failing side of grown8's bracket (d = 256) to a pass? If not, do the
coverage-related errors still go away?

## Conditions

grown8, d = 256, 16,000 updates, standard loss, `bank-set-map-linear`, seeds 450–453.

| Sampling | Fits |
|---|---|
| original windows (`orig`) | reused: scaling v1 group A, grown8 d = 256 |
| singleton coverage (`cover`) | **4 new fits** |

The sampler, model, learning rate, batch, mapping loss, evaluation sets, gates and thresholds are those of coverage
repair v1 and scaling v1, unchanged. The fixed-share loss is not run.

## Measures

As coverage repair v1, at this fixture:

1. **The original gate, unchanged.** Seed mean, per-seed pass and failing checks, values, and still-improving
   status.
2. **Coverage reads.** Singleton chains over people-domain structured types (lengths 1–4, latent free-running),
   by start group:
   - **uncovered:** levels 0–2, 14 people;
   - **window root:** level 3, 16 people;
   - **other:** levels 4–6.

   Per group: the empty-answer failure rate and the non-empty F1.
3. **Training appearances** per entity and relation, singleton and larger. They are counted during training for
   `cover`, and reconstructed for `orig` by replaying the batch stream, checked against the recorded positive-target
   counts.

## Predictions

**[hypothesis]** unless tagged.

- **[derived]** `orig` gives the 14 uncovered people zero input appearances; `cover` gives each about 56 per
  people-domain relation.
- `cover` lowers the uncovered and window-root empty-answer failure toward the "other" level.
- **The gate still fails at d = 256.** The original failures are F1 checks across acquisition and composition,
  not empty rejection, and the fits were still improving at the end of training. Coverage should change little of
  that.

## Decision rule

**Validity.**

- If replay does not reproduce the recorded positive-target counts of the `orig` fits, the `orig` appearance read
  is not reported.
- If a reused checkpoint's hash differs from its record, no new read is taken from it.
- If `cover` gives any uncovered person fewer than 25 singleton appearances for any people-domain relation, the
  intervention did not happen as specified and nothing is read. (25 is under half the expected 56.)

**Coverage repaired** means both of these hold for the uncovered and window-root groups:

- empty-answer failure ≤ 0.05;
- non-empty F1 no more than 0.05 below the "other" group's.

| Outcome | Condition | Stated as |
|---|---|---|
| **Pass** | Gate passes on the seed mean and in ≥ 3 of 4 seeds | With coverage, grown8's needed d is at most 256 at 16,000 updates. The scaling picture changes enough to justify finding the new grown boundary |
| **Coverage repaired, gate fails** | Coverage repaired, but no pass | Another limitation remains at d = 256. The failing checks are reported, with the still-improving status |
| **Coverage errors persist** | Coverage not repaired | Coverage per person (about 56 singleton appearances) is a concrete concern at this size |

Any of these is reported with per-seed results. A seed-mean pass resting on fewer than 3 seeds is not a pass.

**Scope.** One point. It does not give a new grown bracket or growth interval, and says nothing about the copies
family or the fixed-share loss there. Any follow-up is the user's decision.

## Prior work

As [coverage repair v1](set-operators-coverage-v1.md#prior-work) (Land and Bartolo 2024 on under-trained inputs
with tied embeddings; long-tail entities in graph embedding). No new search: the question is the same mechanism at
a larger class size.

## Scaling

Singleton coverage per person at fixed updates falls as 1/|class|: about 220 at grown2, 56 here. This point tests
whether that is still enough. At larger n, or with coverage that falls below what a hop needs, the options are more
updates or coverage at every set size.

## Computation contract

**Theoretical costs.**

- Per update: O(B·(d² + n·d)) plus O(B·n) for counting, as coverage repair v1.
- Replay: O(T·B·n) per `orig` fit.

**Expected time.**

- The original grown8 d = 256 fits at 16,000 updates took 344–384 s each with 5 workers loaded: training
  327–366 s, evaluation 15–17 s, peak RSS about 520 MiB.
- Four fits on 4 workers should take about 6–7 minutes. Replays and coverage reads on 8 checkpoints add a few
  minutes.
- A brief timing check (the smoke run) confirms this before the main run.

**Hard cap: 30 minutes of wall time.** After the cap no new fit starts, finished fits are kept as durable records,
and any unfinished part is reported as incomplete.

Measured timing goes to `reports/set-operators-coverage-grown8-v1-runtime.json`. No tuning.

## Runner and commands

`experiments/set_coverage_grown8.py` imports `experiments/set_coverage.py`. It reuses its
sampler, counting, replay and reads, with the fixture, d, losses, floor and cap set as above, and adds this
contract's classification.

```
EV_WORKERS=4 .venv/bin/python -m experiments.set_coverage_grown8
EV_SMOKE=1 EV_WORKERS=2 .venv/bin/python -m experiments.set_coverage_grown8   # 200 updates, seed 450
```

Reports: `reports/set-operators-coverage-grown8-v1{.json.gz,-summary.json,-runtime.json}`.
