# Set operator count-preserving mapping target v1 (contract)

2026-11-09. **Frozen 2026-11-09**; changes after this point go in the results doc as deviations. Built from the external [proposal](set-operators-count-target-v1-proposal.md)
after the [threshold calibration results](set-operators-threshold-calibration-v1-results.md). Results will go in
`docs/set-operators-count-target-v1-results.md`.

## Background

At copies8 (n = 688), d = 256, the scaling v1 recipe (`bank-set-map-linear`, 16,000 updates) fails the gate in 0
of 4 seeds:

- The upward hop (`child`) ranks the right parent first, but a singleton's output carries about 0.81 of the
  parent's code, which falls below the decision threshold.
- Per-relation threshold calibration repaired every one-step check but left held-out 2-hop F1 at 0.875. The
  shortfall is almost all `child/child` (0.01 → 0.27).

**The candidate cause is the mapping target.** The mapping loss pulls the hop output toward `code(Y)`, the code of
the deduplicated image set. **[derived]** For a merge (two siblings, one parent):

- each sibling alone has target x_p;
- the pair has target x_p too, but a linear hop gives the pair the sum of the two singleton outputs.

No linear hop meets both, and the fitted one-step scale (about 0.81) lies between them. The exact construction,
which scores 1.00 on every read, does not deduplicate: M = Xᵀ A X maps a set to the sum of its path counts.

## Question

At copies8, d = 256, does replacing the deduplicated mapping target with a count-preserving one remove the upward
shrinkage? Does that repair two-hop upward chains and the gate? Does count accumulation damage other answers?

## Change under test

**Count target** (`count`). The mapping loss becomes ‖h_r(c(S)) − sg(c_count(r(S)))‖²/d.

- c_count(r(S)) = Σ_b m_b x_b, where m_b = Σ_{a∈S} A_r[a, b] is the number of members of S that reach b.
  Two siblings give 2·x_p.
- **Unchanged:** the membership loss, which keeps a boolean target (BCE over n candidates, the standard share);
  the model; d; the optimizer and learning rate; the batch; the updates; the initialization seeds; the sampler
  (the original windows); the evaluation sets; the gates; and the thresholds.
- The original windows are kept, not `cover`, because the comparison reuses windowed fits and copies8 has no
  coverage gap. In copies8 a window is a whole copy.
- **[derived]** With count targets, an exact linear solution composes: two hops of counts give the two-hop path
  counts. That is what the exact construction does. Whether training finds it at d = 256 is the question.
- Multiplicities can grow along chains. Through merges, a set's path counts can exceed 1, which raises member
  scores and also the crosstalk they carry. Measure 3 reads this.

## Conditions

copies8, d = 256, 16,000 updates, seeds 450–453.

| Mapping target | Fits |
|---|---|
| deduplicated (`orig`) | reused: scaling v1 group A |
| count-preserving (`count`) | **4 new fits** |

**Decoders.**

- **Primary:** the original threshold, score > 0.
- **Secondary, reported separately:** the threshold calibration v1 procedure (per-relation τ on the same fixed grid,
  6,400 calibration queries per checkpoint, evaluation duplicates dropped), applied to the `count` fits. The
  calibrated `orig` results come from that experiment's report.

## Measures

1. **Upward strength and direction after one and two hops,** measured directly. It applies to singleton chains
   from every person with a parent (`child`) or grandparent (`child/child`). For the output v and the true target
   t:
   - scale = x_tᵀ v / x_tᵀ x_t;
   - direction = cos(v, x_t).

   Reported as medians and quartiles, for `orig` and `count`. The same is read for `parent` and `parent/parent`, as
   a fan-out reference.
2. **Chain accuracy and the gate:**
   - `child/child` F1;
   - per-type held-out 2-hop F1;
   - the full original gate (seed mean, per-seed pass and failing checks, values);
   - still-improving status.
3. **Where counts could hurt:**
   - Sibling merges: whether the pair of siblings decodes to exactly the parent.
   - Large sets: single-hop F1 per relation at 9–16 members, and set-chain F1 at 9–16.
   - Empty answers: every empty-rejection check.
   - The fan-out and other relations: `parent`, `owns`, `made-in`, `likes` and the cycle relations, one-hop F1 per
     relation and set size.
   - Mapping residuals against the boolean set code (scaling v1's read) and against the count code.

## Predictions

**[hypothesis]**

- The `count` upward scale after one hop is near 1 (it was 0.81), and after two hops near 1 (not measured before;
  0.66 if compounding held).
- `child/child` F1 rises well above 0.27.
- Whether the gate passes is open. Crosstalk from accumulated counts may cost precision on large sets and merges.

## Decision rule

**Validity.** If a reused checkpoint's hash differs from its record, it is not read. A non-finite loss during
training stops that fit, and it is reported as failed.

**Main reading,** on the original decoder:

| Outcome | Condition | Stated as |
|---|---|---|
| **Supports the mapping-conflict explanation** | One-hop upward scale ≥ 0.95 and two-hop ≥ 0.90 (medians, pooled over seeds), and `child/child` F1 ≥ 0.80 | Removing the merge contradiction removes the shrinkage and repairs two-hop upward chains |
| **Another limitation** | The scale conditions hold, but `child/child` F1 < 0.80 | The shrinkage is gone, but the chains are not repaired |
| **Shrinkage not removed** | One-hop scale < 0.95 or two-hop < 0.90 | Count targets did not remove the shrinkage in training |

**Cost of counts,** flagged with any outcome. Each item is compared with `orig` on the original decoder, seed
means:

- any empty-rejection check falls below 0.95, or falls by more than 0.02;
- sibling-pair exactness falls below 0.95;
- single-hop F1 at 9–16 members falls by more than 0.05 on any relation;
- the one-hop F1 of `parent`, `owns` or `made-in` falls by more than 0.02.

If flagged, the result is stated as: removing the mapping contradiction alone is insufficient.

**Gate,** reported separately. It passes on the seed mean and in ≥ 3 of 4 seeds.

**Calibrated decoder:** reported as a secondary read and not classified.

**Scope.** One fixture and one d. It is not a scaling result. If `count` changes the recipe, its scaling is a
separate contract. Any follow-up is the user's decision.

## Prior work

- **[derived]** Relational composition under bag (multiset) semantics is linear: the image of a count vector under
  A is cA, and two hops give c A₁ A₂, the path counts. Under set semantics, a threshold after each hop is needed
  to deduplicate. The exact construction in scaling v1 (M = Xᵀ A X) uses bag semantics with one final threshold,
  and scores 1.00.
- **[familiar]**
  - Bag semantics against set semantics in relational query languages (SQL's default bag semantics, and DISTINCT).
  - Path counting by powers of an adjacency matrix.
  - Superposition codes (holographic reduced representations, vector symbolic architectures), which bundle by
    addition and so carry multiplicities, with crosstalk growing in the number of bundled items.
- **[familiar]** Knowledge-graph query embedding (e.g. GQE, Query2Box) applies learned projections without an
  intermediate deduplication step. These systems are trained end to end on query answers, not with a per-hop
  set-code target.
- **Known failure mode:** multiplicities grow along paths with many routes, and crosstalk grows with the bundled
  count. Measure 3 checks this on merges and large sets.

## Scaling

- Count targets change no cost per update. Computing m_b is one sparse product per example, O(|S| · deg).
- Multiplicities are bounded by the number of paths. In copies8 the maximum path multiplicity is 2 at length 2
  and 4–6 at length 4 (scaling v1 fixture reads). In graphs with many convergent paths, counts and crosstalk would grow, and a
  deduplicating step (a threshold or normalisation) would be needed somewhere in the chain.
- This experiment tests one point only.

## Computation contract

**Theoretical costs:** O(B · (d² + n·d)) per update, as scaling v1. Count targets replace a boolean OR with an
integer sum, of the same order. The reads are O(starts × length × (d² + n·d)).

**Expected time.**

- copies8 d = 256 fits took 309–335 s each at 18–20 ms per update, single-threaded (scaling v1, 5 workers).
- Four fits in parallel take about 6–7 minutes. The evaluation, reads and calibration of 8 checkpoints add a few
  minutes.
- A smoke run (200 updates, seed 450) checks timing first.

**Hard cap: 30 minutes.** After the cap no new fit or read starts, finished fits are kept as durable records, and
any unfinished part is reported as incomplete.

The runner sets the one-thread math-library limit before importing numpy. Measured costs go to
`reports/set-operators-count-target-v1-runtime.json`. No tuning beyond the contracted calibration.

## Runner and commands

`experiments/set_count_target.py` imports `experiments/set_scaling.py` and
`experiments/set_threshold_calibration.py`. It adds the count-target loss, the strength and direction reads, and
this contract's classification. It is resumable through durable per-fit records.

```
.venv/bin/python -m experiments.set_count_target
EV_SMOKE=1 .venv/bin/python -m experiments.set_count_target    # 200 updates, seed 450
```

Reports: `reports/set-operators-count-target-v1{.json.gz,-summary.json,-runtime.json}`.
