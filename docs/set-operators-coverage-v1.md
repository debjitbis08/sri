# Set operator coverage repair v1 (contract)

2026-11-09. **Frozen 2026-11-09**; changes after this point go in the results doc as deviations. Built from the external [proposal](set-operators-coverage-v1-proposal.md) after
the [scaling v1 results](set-operators-scaling-v1-results.md). Results will go in
`docs/set-operators-coverage-v1-results.md`.

## Background

In scaling v1, the grown fixture at s = 2 (`grown2`, n = 174) never passed the gate at any d up to 256. A post hoc
read located the failure:

- Training sets are drawn from windows, which in the grown family are two depth-3 subtrees rooted at level L − 3.
  In grown2 (L = 4) the two tree roots, level 0, never appear in any training input set.
- Singleton chains are evaluated from every start. Empty-answer chains starting at the uncovered level output
  members anyway, at rates far above other starts.

At d = 128, pooled over 4 seeds:

| | Uncovered level | Window-root level | All other levels |
|---|---|---|---|
| empty-answer failure, 16,000 updates | 0.53 (170/320) | 0.28 (140/496) | 0.012 |
| empty-answer failure, 64,000 updates | 0.90 | 0.53 | 0.032 |

Neither a larger d (d ≥ n also fails) nor longer training repaired it. That diagnosis is correlational: it shows
where the errors are, not that missing input coverage causes them. This experiment intervenes on coverage alone.

## Question

At grown2, d = 128, 16,000 updates: does giving every entity singleton input coverage repair the failure? And does
the repair depend on the loss weighting?

## Change under test

**Singleton coverage sampling** (`cover`). In each training example the relation and size are drawn as before, and
the window is drawn as before, consuming the same random draws. If the size is 1, the single member is drawn from
the whole domain class instead of the window. Sizes 0 and 2–8 are unchanged. The set-size distribution and the
relation mix are therefore unchanged.

- Expected input appearances at 16,000 updates (64 per batch, 8 relations, sizes 0–8 uniform, 62 people): about
  16,000 · 64 / (8 · 9 · 62) ≈ 229 singleton appearances per person, per people-domain relation (parent, child,
  owns, likes).
- In grown2 the other classes are expected to be fully covered already, since their windows slide over the whole
  class. Only people should change in coverage; the appearance counts check this.
- The random stream after the first singleton differs from the original run's, because the draw is made from a
  different pool. The two arms are therefore not paired per seed beyond sharing the initialization seed.

**Not changed:** the model (`bank-set-map-linear`, K = 4), d, learning rate 1e-3, batch, updates, mapping loss,
initialization seeds, evaluation sets, gates and thresholds. The runner is `experiments/set_scaling.py`, imported,
with only the batch sampler switched.

## Conditions

grown2, d = 128, 16,000 updates, seeds 450–453.

| Sampling | Standard loss (`std`) | Fixed-share loss (`share`) |
|---|---|---|
| original windows (`orig`) | reused: scaling v1 group A | reused: scaling v1 group E |
| singleton coverage (`cover`) | **4 new fits** | **4 new fits** |

Reused fits are loaded from their durable records. Their checkpoints are checked against the recorded SHA-256
before any new read is taken from them.

## Measures

1. **The original evaluation, unchanged.** Scaling v1's windowed gate (acquisition, composition, set chains,
   order and identity) with the same thresholds. Reported as seed mean, per-seed pass, failing checks and limiting
   values.
2. **Coverage reads.** Singleton chains over people-domain structured types (parent, child, owns and made-in
   combinations, lengths 1–4, latent free-running), split into three start groups:
   - **uncovered:** levels 0 to L − 4 (in grown2, the 2 roots);
   - **window root:** level L − 3;
   - **other:** levels below.

   Per group: the empty-answer failure rate (fraction of starts with an empty true answer where any member scores
   above 0), and F1 on starts with a non-empty answer. Pooled over seeds, with per-seed values.
3. **Training appearances.** For each entity and relation, the number of training examples whose input set
   contains it, split into singleton and larger sets.
   - For the `cover` fits, counted during training.
   - For the reused `orig` fits, reconstructed by replaying the dedicated batch random stream
     (`default_rng([seed, 2])`) without training. The replay is checked by matching the recorded count of
     generated positive targets exactly.
4. **Gate learning curves and still-improving status**, as in scaling v1 (descriptive).

## Predictions

**[hypothesis]** unless tagged.

- **[derived]** `orig` gives zero input appearances to the 2 grown2 roots, and `cover` gives each of them roughly
  229 per people-domain relation.
- `cover` lowers the uncovered empty-answer failure under both losses.
- The window-root group improves less: its members already appear as inputs, and its failures come from upward
  hops that leave the window.
- The gate outcome is open. scaling v1's failing checks were empty rejection on novel length-3/4 chains and
  held-out 2-hop, which the uncovered and window-root starts feed.

## Decision rule

**Validity.**

- If replay does not reproduce the recorded positive-target counts of the `orig` fits, the appearance read for
  `orig` is not reported.
- If a reused checkpoint's SHA-256 differs from its record, no new read is taken from it.
- If `cover` does not give every uncovered person at least 100 singleton appearances per people-domain relation,
  the intervention did not happen as specified and nothing is read.

Each `cover` arm (std and share) is classified against the `orig` arm with the same loss:

| Outcome | Condition |
|---|---|
| **Repaired** | The gate passes on the seed mean and in at least 3 of 4 seeds; the uncovered and window-root empty-answer failure are each ≤ 0.05; "other" empty-answer failure is no more than 0.01 above `orig`; and "other" non-empty F1 is no more than 0.02 below `orig` |
| **Partial** | Not repaired, but the uncovered empty-answer failure is at most half of `orig`'s |
| **Not repaired** | The uncovered empty-answer failure is more than half of `orig`'s |

Reading the two arms together:

- If `cover`/std is repaired, coverage alone suffices at this point.
- If only `cover`/share is repaired, the repair needs the loss correction too.
- If both are partial, coverage mattered but was not the whole problem. The remaining failing checks are reported
  by start group.
- If both are not repaired, the coverage diagnosis is reconsidered. No larger run follows from this experiment.

Per-seed results are reported in every case. A seed-mean pass resting on fewer than 3 seeds is not a repair.

**Scope.** This tests one repair at one point (grown2, d = 128). It does not address the scaling law, the d = 32
long-chain collapse at n = 86, mixed-set generalization, or other grown scales. Any follow-up is the user's
decision and is contracted separately.

## Prior work

Searches 2026-11-09:

- "knowledge graph embedding entities rarely seen as head degrade link prediction long-tail entity frequency";
- "tied input output embeddings tokens never seen as input under-trained embeddings glitch tokens".

Earlier sources are in [scaling v1](set-operators-scaling-v1.md).

- **[abstract]** [Land and Bartolo 2024, "Fishing for Magikarp"](https://arxiv.org/abs/2405.05417):
  - language-model tokens that rarely or never appear in training inputs stay under-trained and cause unwanted
    outputs;
  - in tied-embedding models the shared matrix still receives output-side gradient, so the input-side deficit is
    not visible from training loss.

  Our model ties input codes and scoring the same way: `c(S) = Σ x_b` and the score `x_bᵀ v + β` share `E`. An
  uncovered entity is trained only as a scored candidate and as a target, never as the source of a hop.
- **[search excerpt; not read]** Knowledge-graph embedding work on long-tail entities:
  - [Mohamed et al. 2020, popularity-agnostic evaluation](https://auai.org/uai2020/proceedings/440_main_paper.pdf):
    standard metrics are biased toward frequent entities; they propose stratified metrics;
  - [a survey of imbalanced learning on graphs](https://arxiv.org/abs/2308.13821).

  Both support reading results by entity coverage group rather than pooled. Measure 2 does this.
- **[familiar]** Training-distribution coverage (covariate shift): a model is not expected to be correct on inputs
  outside the support of its training inputs. This is the standard explanation. The test here is whether coverage
  at singleton size is enough for chains through those entities.
- **Known failure modes, and their handling here:**
  - the fix not reaching the inputs: appearance counts, and a validity floor;
  - a pooled metric hiding a group: start groups reported separately;
  - a seed-mean pass on one seed: 3-of-4 required;
  - the fix degrading covered entities: the "other" group bounds.
- **Cheaper alternatives:** none cheaper than 8 fits at this size. Windows rooted at every level (coverage at
  every set size) is the broader fix. It is left out because it changes the set statistics that scaling v1
  matched.

## Scaling

Singleton coverage adds no cost per update: it draws one index from a larger pool.

- Per-entity singleton coverage at fixed updates falls as 1/|class|. At grown8 (254 people) and 16,000 updates
  it would be about 56 per person per relation. At larger n it needs proportionally more updates, or coverage
  that is not limited to singletons.
- The uncovered set grows with depth: 2(2^(L−3) − 1) people (2, 6 and 14 at s = 2, 4 and 8).

This experiment tests the mechanism at one size only. How coverage interacts with scale is a separate question.

## Computation contract

**Theoretical costs.**

- Per update: O(B·(d² + n·d)), the same as scaling v1, plus O(B·n) for the appearance counts.
- The replay for one `orig` fit is O(T·B·n), with no model.
- Coverage reads: O(types × starts × length × (d² + n·d)).

**Measured** (nondeterministic, in `reports/set-operators-coverage-v1-runtime.json`): wall and CPU time per fit
and phase, ms per update, peak RSS, and replay and read time.

**Expected time.** Scaling v1's grown2 d = 128 fits at 16,000 updates took 73–83 s each, with 5 workers loaded:
training 70–80 s and evaluation 2 s, at 430–490 MiB peak RSS. Eight fits on 4 workers should take about 3 minutes,
plus coverage reads on 16 checkpoints and 8 replays.

**Hard cap: 45 minutes of wall time,** including training and evaluation. After the cap no new fit starts.
Finished fits are kept as durable records, and any unfinished condition is reported as incomplete.

No tuning is run.

## Runner and commands

`experiments/set_coverage.py` imports `experiments/set_scaling.py`. It adds the
`cover` sampler, appearance counting, the replay, the coverage reads and the cap. It is resumable through durable
per-fit records in `runs/set-operators-coverage-v1/done/`.

```
EV_WORKERS=4 .venv/bin/python -m experiments.set_coverage           # main
EV_SMOKE=1 EV_WORKERS=2 .venv/bin/python -m experiments.set_coverage  # smoke: 200 updates, seed 450, both losses
```

Reports: `reports/set-operators-coverage-v1{.json.gz,-summary.json,-runtime.json}`.
