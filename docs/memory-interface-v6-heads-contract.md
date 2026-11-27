# Memory interface v6: heads-design contract on fresh seeds (frozen)

2026-11-27. The user chose to freeze a fresh-seed contract with `base` and `noise` only (option 1 of the
[sets-world probe](memory-interface-v6-sets-world.md)), dropping `caps`, and not to tune the noise schedule further on
seed 520. Seeds, arms and world are the user's; the readings and the decision rule are mine, fixed here before the
run. `experiments/memory_interface_v6_heads_contract.py`; heads only.

## Question

On the probe seed (520), annealed branch-score noise repaired the one union `base` missed at 819 told rows (relation
15), and cost perm sets at 51 (0.715 against 0.888, all in relation 17). Both effects rest on one seed and one failing
relation each. This contract asks whether either is systematic.

## Frozen design

Everything is the probe's, unchanged. Only the seed varies.
- **World:** the expanded set world, 26 relations: v5's 12 maps and 8 two-map unions, plus `class` (lin, par),
  `ball` (r1, r2) and `order` (bin, gauss). The new relations come from the separate generator (rng seed·10 + n + 31,
  told masks seed·10 + n + 37). n = 1,024 entities, P = 10 features.
- **Model:** stage B's `mix2-cos`. Views `lin` and `nl`, each with K = 4 soft-OR bilinear heads. Prequential Fixed
  Share mixture (η = 0.1, α = 0.01) with the answer-likelihood score. Told rows are streamed over the first half.
  AdamW lr 3e-3 with cosine from update 0, weight decay 0.1 on B and the branch codes, 48,000 updates, batch 64,
  d = 64, H = 64.

| arm | readout |
|---|---|
| `base` | `kb4` |
| `noise` | `kb4`, plus σ(t)·ε on each branch score before the logsumexp, in training forwards only. One draw per relation, branch and source row. σ(t) = 2.0 × a cosine from 1 to 0 over the first half of training, then 0 |

- **Seeds 546–550.** 546–547 are the two v6 seeds held back and never read (the amended v6 run stopped before them).
  548–550 are new. Seed 520 is not counted.
- **Fractions** f = 0.05 (51 told rows) and 0.8 (819).
- **20 fits.**

## Readings (fixed before the run)

Untold rows, mixture read. Cells are exact for maps and v5's sets, and F1 for the new families, as in the probe.

**Per arm and seed** (the probe's readings):
- **`unions ≥ 0.95 at 819`:** how many of the 8 two-map unions reach exact ≥ 0.95.
- **`old general`:**
  - at 819, maps for perm, parity and cond with told ≥ 0.99 and untold ≥ 0.90;
  - at 51, perm map exact ≥ 0.50 and perm set F1 ≥ 0.50.
- **`general`:** `old general`, with F1 ≥ 0.90 at 819 for class, ball and order.

**Per arm:** `general` on at least 4 of the 5 seeds.

**Comparisons** (paired by seed):
- **`base capture occurs`:** `base` has fewer than 8 unions on some seed.
- **`noise repairs unions systematically`:** `noise`'s total over the 5 seeds (of 40) is above `base`'s, and `noise`
  is ≥ `base` on every seed.
- **`noise costs perm sets at 51 systematically`:** the mean of noise − base for perm set exact at 51 is below
  −0.02, and the difference is below −0.02 on at least 3 seeds.
- **`noise costs nothing on average`:** every cell, at both fractions, has a mean paired difference ≥ −0.02.

**Decision rule** (which heads design is connected next to the snap predictor and chains):
1. If `noise` is `general` on ≥ 4 seeds, repairs unions systematically and costs nothing on average: **`noise`**.
2. If `noise` is `general` on ≥ 4 seeds and repairs unions, but has a cost: **trade-off**. Neither design is chosen
   automatically. The costs are reported and the user decides.
3. Otherwise, if `base` is `general` on ≥ 4 seeds: **`base`**, the simpler design.
4. Otherwise, if only `noise` is: **`noise`**.
5. Otherwise: **no heads design is confirmed.**

If `base capture occurs` is false, `noise` cannot repair anything: rule 1 cannot fire, and the choice falls to rule 3
(or to rule 2's trade-off check, which also fails). This is intended. With no capture to repair, the simpler
design wins.

Diagnostics with no pass mark: per-relation reads, live branches per relation and view, the mixture weights, the
trajectories, and whether the probe's two loci (relations 15 and 17) recur.

**Expected [hypothesis]:**
- `base` captures one or two unions on some seeds at 819. Seed 520 lost one, and the parity-set diagnostic found one
  memorised relation per fit.
- `noise` repairs them.
- The 51-row cost is seed variance. On the probe it sat in one relation whose told rows `noise` failed to fit,
  while perm maps rose.
- If the cost is systematic, the reason is that the noise (σ = 2 until about 12k updates) is large against the
  branch scores of the few told rows at 51, so the fit lags.

## Prior work

As in the probe:
- Noise on routing scores is noisy top-k gating (Shazeer et al. 2017).
- Annealed noise that lets components split is deterministic annealing (Rose 1998) **[familiar]**.

What earlier results predict:
- **Capture is real but uncommon in joint training:** one relation of 8 on seed 520, one per fit in the parity-set
  diagnostic. So 5 seeds may show only a few captured unions, and the comparison of unions may rest on few events.
  Rule 1 needs `noise` ≥ `base` on every seed, so it cannot pass on a single lucky seed.
- **The frozen-code refit showed that a fresh `kb4` head captures every set** when it fits from cold, while
  one-target-per-branch readouts do not. The noise is meant to remove that pressure during training.
- **Known failure modes:**
  - the noise may delay fitting at small told counts (the probe's relation 17);
  - σ = 2 may not unstick a branch that grows early.
- **Cheaper alternative:** none that keeps the readout general. Noisy-OR pointers and unit-norm caps are
  generator-shaped, and were dropped by the user.

## Scaling

Unchanged from the probe:
- Training cost is linear in the number of relations R. The noise adds O(R · K · S) per update.
- The mixture adds O(R · V) per arriving row.
- Checkpoint reads cost 2V full reads, O(R · n² · K · D), every 2,000 updates.

## Computation

- 20 fits on 4 workers, float32 on a GTX 1650 (4 GB). Probe fits took 3,337 s (51) and 4,154 s (819) at 4 workers.
- Estimate: 5 waves at about 3,750 s, so about 5–5.5 h wall.
- A smoke run of all 20 fits (200 updates) took 7.4 min.
- Runtime JSON: `reports/memory-interface-v6-heads-contract-runtime.json`.
- Selection cost behind this contract (wall):
  - stage A 3,968 s;
  - stage B 3,004 s;
  - parity-set diagnostic 1,599 s;
  - readout refit 3,095 s plus an unrecorded first launch;
  - sets-world probe 5,801 s.

## Results (ran 2026-11-27)

20 fits, 18,979 s wall (5.3 h) with 4 workers, at revision ef2959a. Results are in
`reports/memory-interface-v6-heads-contract.json.gz` (gzip -n -9; the uncompressed SHA-256 is
`beaeb6d2bc4268a930e3caacde37f3b00906355f8cf70fc18b9f66036608735e`). Timing is in `-runtime.json`.
- Train wall per fit: 3,320–3,462 s at 51 rows. At 819 rows, 1,997–4,234 s; the last wave ran on 2 workers.
- 72,173 worker CPU s in total.
- Peak CUDA 0.30 GB per fit.

Untold exact, mean over seeds 546–550 [min–max], mixture read:

| arm | f | perm map | perm set | parity map | parity set | cond map | cond set | class | ball | order |
|---|---|---|---|---|---|---|---|---|---|---|
| `base` | 51 | 0.880 [0.79–0.98] | 0.460 [0.23–0.76] | 0.024 | 0.000 | 0.095 | 0.000 | 0.963 | 1.000 | 0.021 |
| `noise` | 51 | 0.921 [0.90–0.97] | 0.599 [0.27–0.83] | 0.029 | 0.000 | 0.165 | 0.001 | 0.980 | 1.000 | 0.035 |
| `base` | 819 | 1.000 | 1.000 | 1.000 | 0.953 [0.89–1.00] | 1.000 | 1.000 | 1.000 | 1.000 | 0.972 |
| `noise` | 819 | 1.000 | 1.000 | 1.000 | **1.000** | 1.000 | 1.000 | 1.000 | 1.000 | 0.985 |

Order F1 is 0.986–0.993 at 51 and 1.000 at 819 in both arms.

**Readings:**

| seed | `base` unions (of 8) | `noise` unions (of 8) | `base` perm set at 51 | `noise` perm set at 51 | noise − base |
|---|---|---|---|---|---|
| 546 | 7 | 8 | 0.507 | 0.829 | +0.322 |
| 547 | 8 | 8 | 0.761 | 0.637 | −0.124 |
| 548 | 8 | 8 | 0.363 | 0.537 | +0.173 |
| 549 | 6 | 8 | 0.229 | 0.727 | +0.498 |
| 550 | 7 | 8 | 0.437 | 0.266 | −0.171 |
| total / mean | 36 | 40 | 0.460 | 0.599 | +0.140 |

- **`general`:** both arms on 5 of 5 seeds.
- **`base capture occurs`: yes.** `base` has fewer than 8 unions on 3 seeds.
- **`noise repairs unions systematically`: yes.** `noise` has 40 unions against 36, and is ≥ `base` on every seed.
- **`noise costs perm sets at 51 systematically`: no.** The mean difference is +0.140. Only 2 seeds are below −0.02.
- **`noise costs nothing on average`: yes.** Every cell's mean paired difference is ≥ 0. The smallest is 0.000, and
  the largest are perm sets at 51 (+0.140), cond maps at 51 (+0.070) and parity sets at 819 (+0.047).

**Decision: rule 1. `noise` is the heads design carried forward** to the snap predictor and multi-step chains.

**Diagnostics:**
- **Every union `base` misses is a parity union:** relation 15 on seeds 546 (0.888), 549 (0.815) and 550 (0.766),
  and relation 13 on seed 549 (0.863). So the probe's locus (relation 15) recurs on 3 of 5 seeds.
  - The miss is memorisation in `nl`: told rows are fit (≥ 0.998) and `nl` holds mixture weight 0.98.
  - It is not tied to one branch count. On relation 15, `base`'s `nl` view has 2, 3 and 4 live branches on the
    failing seeds, and 2 on the seeds that pass. `noise` uses 3–4 live branches there on every seed.
- **The 51-row perm-set cell varies more across seeds than between arms.** `base` ranges 0.23–0.76 and `noise`
  0.27–0.83.
  - The probe's relation-17 locus recurs once: `noise` on seed 550 reads 0.034 on relation 17, against 0.688 for
    `base`.
  - Told perm-set fit at 51 is incomplete in both arms on some seeds: `base` 0.627 and 0.706 on 549–550, `noise`
    0.765 on 548.

**Prediction check:**
- `base` captures one or two unions on some seeds: held (1, 2 and 1 on three seeds).
- `noise` repairs them: held on every seed.
- The 51-row cost is seed variance: held. On average `noise` is better at 51.
- The noise-lag explanation of a systematic cost: not needed, since the cost is not systematic.

**Limits:**
- Unions differ by 4 relations in 40, all of them parity unions, so the repair is shown for one kind of union.
- Parity and conditional rules are still not learned at 51 rows by either arm (≤ 0.17 exact). `general` at 51
  only asks about perm.
- The ordering family did not separate the arms (see the probe).

## Review notes (post hoc, 2026-11-27)

An external review of 61f959e matched every number and reading above to the artifacts, and raised four points from
the raw data. I checked each against the report and the code. None changes a reading or the decision.

1. **At 819, `noise` fits parity sets sooner, during the end of the anneal.** In `nl`'s read (parity sets, untold
   exact), `noise` first reaches ≥ 0.99 at update 20,000–22,000 on every seed, while σ is still 0.13–0.03, and
   stays ≥ 0.993 afterwards. `base` reads 0.615–0.904 at 26,000. It reaches ≥ 0.99 only on 547 (38,000) and 548
   (30,000), and ends at 0.894–0.964 on the other three seeds. The review placed `noise`'s convergence after the
   anneal; it comes slightly before.
2. **Two sharp 51-row collapses go with `lin` failing to fit told rows.** Both are near zero untold: `base` on
   seed 548, relation 12 (0.024), and `noise` on seed 550, relation 17 (0.034).
   - On those fits, `lin`'s told perm-set read is 0.480 and 0.490. `nl` fits the told rows (1.000), and Fixed Share
     moved weight to `nl` (w_lin 0.202 and 0.266 at the end), so the mixture's told read hides the failure.
   - Over the 5 seeds, `lin`'s told perm-set exact at 51 is 0.690 for `base` and 0.833 for `noise`. Untold perm-set
     F1 is 0.708 and 0.770.
   - The per-view told reads are stored per family, not per relation, so the link to relations 12 and 17 is at
     family level. It is an association: the run does not show that `lin`'s told fit causes the untold gain.
3. **Parity-union draws differ in weight, but weight does not explain every miss.** In v5's generator, relations
   13, 15 and 18 are identically distributed. Each is a union of two parity maps, and each output coordinate takes
   a second bit with probability 1/2. Replaying the draws gives the number of two-bit products per map:

   | seed | r13 | r15 | r18 |
   |---|---|---|---|
   | 546 | 2 + 4 | **2 + 3** | 4 + 4 |
   | 547 | 2 + 4 | 5 + 5 | 5 + 3 |
   | 548 | 3 + 3 | 2 + 5 | 3 + 5 |
   | 549 | **4 + 6** | **8 + 6** | 3 + 5 |
   | 550 | 4 + 4 | **8 + 4** | 5 + 4 |

   Bold marks `base`'s misses. The two heaviest draws (relation 15 on 549 and 550) are missed. But relation 15 on
   546 is the lightest draw in the table and is also missed (0.888). So draw weight may contribute, but it is not
   the whole cause. `noise` passes every draw.
4. **`lin` learning `class/par` (relation 21) replicates and is explained.**
   - `lin` reads 1.000 untold on relation 21 at 819 on all 5 seeds in both arms, with 2 live branches (3 for
     `base` on 550).
   - `lin`'s code has a learned bias (E = normalize(zW + b)), so its bilinear score has linear and constant terms
     as well as products z_i[k] z_j[l].
   - Two branches cover the relation: z_j[a] + s z_i[c′] z_j[b] > 1.5, and its negation with both signs flipped.
     The first holds exactly when z_j[a] = 1 and z_j[b] = s z_i[c′]; the second when both are reversed. Their OR is
     z_j[a] z_j[b] = s z_i[c′], so no nonlinear features are needed.
   - This answers the "unexplained" note in the [sets-world probe](memory-interface-v6-sets-world.md). Up to the
     per-row normalisation, the bias makes the readout a quadratic form over (z, 1).

**For the next contract:** `mix2-cos` has two code spaces, one per view, not the single E of v4/v5. At 819, relations
both views fit (perm, class, ball, order) end with weights near 0.50/0.50. Parity sits at 0.97–0.98 on `nl`, and at
51 perm sits at 0.96–0.98 on `lin`. So the snap predictor and chains must choose how to read these spaces: per-view
predictors mixed by the weights, or a single predictor over both views. This decision has to be part of that
contract.

## Reproducibility note (2026-11-28)

Found while preparing the [snap and chains pilot](memory-interface-v6-snap-pilot.md). `SW.Noisy` draws its
branch-score noise from PyTorch's global CUDA generator, which the runner never seeds; its initial seed differs in
every process. `base` fits repeat bit for bit, but `noise` fits do not: two identical smoke runs differ in end weights
by up to about 0.05. Each `noise` fit here (and in the [sets-world probe](memory-interface-v6-sets-world.md)) is one
unrecorded noise draw, so the reported numbers cannot be regenerated exactly.

The readings and the decision are unaffected as results: the noise is random either way, and the comparison is across
5 seeds. But the per-seed `noise` numbers include unrecorded randomness beyond the stated seed, and this contract's
artifacts are not reproducible. Later runners seed the noise from a generator per view.
