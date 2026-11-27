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
