# Fold-in headroom and continuation control v1 (contract)

2026-11-13. Frozen when committed with `experiments/set_fold_in_headroom.py`. Extends
[co-adaptive fold-in v1](set-coadaptive-fold-in-v1-results.md) and takes up suggestion A1 of the
[direction review](direction-review.md). The user approved the proposal ("Yes go ahead"), including the
128,000-update base that the review did not name.

## Background

- Every fold-in variant that places a ninth copy of the copies8 world changes 1–3% of old answers that should not
  change. The contract bar is 1%.
- The co-adaptive results name a missing control: every arm restarts Adam with fresh moments at lr 10⁻³, and that
  alone may change old answers with no new copy.
- The direction review reads the 1–3% as load in a dense linear store (finding 2, **[hypothesis]**): adding the
  copy moves d/n from 0.558 to 0.496, onto the steep part of the scaling tables. No arm has headroom.
- The d = 512 base differs from the d = 384 base in two ways: more dimensions, and better converged at the same
  budget (single-hop set F1 1.000 against 0.996 at 16,000 updates). In the scaling report copies8 d = 256 goes from
  0.92 to 0.994 between 16,000 and 128,000 updates, so the d/n curve depends on budget.

## Question

Of the old-answer changes after co-adaptive fold-in, how much comes from restarting training, how much from
introducing the copy, and does the change fall under the bar with more dimensions or with a longer-trained base?

## Setup

Co-adaptive v1's condition throughout: the `detached` ninth copy (86 entities), told all, v1's loss (BCE plus the
detached mapping term), Adam at lr 10⁻³ with fresh moments, batch 64, seeds 450–453, each base's own calibrated τ_r
(base recipe, bias decoder).

**Bases** (shared bank, std loss, saved by [scaling v1](set-operators-scaling-v1-results.md)):

| Tag | d | Base updates | d/n at 688 | d/n at 774 |
|---|---|---|---|---|
| `d384` | 384 | 16,000 | 0.558 | 0.496 |
| `d512` | 512 | 16,000 | 0.744 | 0.661 |
| `d384-long` | 384 | 128,000 | 0.558 | 0.496 |

**Arms.**

| Arm | Trainable | Queries | Snapshots (verdict in bold) |
|---|---|---|---|
| `ops-interleaved` | new codes, B, α, β | uniform over 9 copies | 2,250, **18,000** |
| `all-interleaved` | every parameter | uniform over 9 copies | 2,250, **18,000** |
| `continue-ops` | B, α, β | uniform over the 8 trained copies; no new copy | 2,000, 2,250, **16,000**, 18,000 |
| `continue-all` | every parameter | the same | the same |
| `bce-frozen` | new codes only (BCE, no mapping term; v1's `fold-in-bce`) | v1's (8/9 new, 1/9 old) | **2,250**, 9,000 |

| Base | Arms run | Arms re-read from saved states |
|---|---|---|
| `d384` | `continue-ops`, `continue-all` | `ops-interleaved`, `all-interleaved` (co-adaptive v1), `bce-frozen` (new entities v1) |
| `d512` | all five | |
| `d384-long` | `ops-interleaved`, `continue-ops` | |

- **Continuation** trains in base training's own world (8 copies, n = 688), so its loss is the base loss. 16,000
  updates give the 8 trained copies the same number of queries as 18,000 updates over 9 copies (1,024,000). The
  18,000 snapshot matches update count instead.
- **Streams.** Introduction arms use co-adaptive v1's initial codes and query stream (`[2099, seed, arm]`), so
  `d384-long/ops-interleaved` sees the queries `d384/ops-interleaved` saw. Continuation uses `[2100, seed, arm]`.
  `bce-frozen` uses v1's streams.
- **Loss code.** The operators are unbound once before the per-relation products. This gives the same values as
  co-adaptive v1's loss with one gradient write (checked in the smoke run).

## Evaluation

All reads are in the 9-copy world with **oracle types**. The new bases have no type gates, so T and C′ are not
read. In continuation arms the ninth copy's entities are absent, as in the pre-introduction system. The old suite,
the unaffected-query mask and the trained-copy suite are therefore the same objects in every arm.

- **R** (oracle part of v1's R): among unaffected old queries, the fraction whose answer differs from the base's
  original prediction is at most 1%, and every A–C component moves by at most 0.01. v1's R also required the gate
  executor. The re-read d384 arms are scored by the same oracle-only rule.
- **P1, P2**: v1's placement criteria for the new copy (introduction arms).
- **Change split**: changed answers that contain a new entity (intrusion) and those that do not (drift).
- **Introduction cost**, per seed: changed fraction of an introduction arm at its verdict snapshot minus that of
  its paired continuation (`ops-interleaved` − `continue-ops`, `all-interleaved` − `continue-all`).
- **Described:** trained-copy single-hop and chain F1, operator and β movement, old-code movement, projection gain,
  first divergent hop of changed chains, and score-minus-τ quantiles for true and false in-type candidates on the
  trained copies, before and after.

## Readings (fixed before the run)

Verdict snapshots: 18,000 (introduction), 16,000 (continuation), 2,250 (`bce-frozen`). "≥ 3 of 4" always means the
same seeds jointly.

**A. Source of the change at `d384`.** Per seed, share = `continue-ops` changed fraction ÷ `ops-interleaved`
changed fraction.
- **restart**: share ≥ 0.5 in ≥ 3 seeds. At least half of the change happens with no copy.
- **introduction**: share ≤ 0.25 in ≥ 3 seeds.
- **mixed**: otherwise.

**B. Headroom.** For `ops-interleaved` on `d512` and on `d384-long`: **placed and held** if P1 and R pass in ≥ 3
seeds; otherwise **placed, with interference** or **not placed**, as in v1.

| `d512` | `d384-long` | Reading |
|---|---|---|
| held | not held | **dimension**: the review's load reading |
| held | held | **convergence suffices**: margins from longer training do it at d = 384 |
| not held | held | **convergence, not dimension** |
| not held | not held | **neither**: the change belongs to the procedure |

**Qualifier.** If a base's `continue-ops` alone exceeds 1% in ≥ 3 seeds, the bar cannot be met there by any
procedure that restarts training at this rate. Change against the base's predictions is then not a measure of
introduction, and the introduction cost above is the number to read.

**Frozen operators.** `bce-frozen` on `d512` at 2,250 is named by the same three levels, beside the re-read `d384`
arm. There the operators do not move, so no restart is involved for them.

## Expectations recorded before the run

- **[hypothesis, direction review]** Load: the change falls under 1% at `d512`.
- **[smoke observation, seed 450, 100–360 updates, no verdict]** With no new copy, 0.7–1.2% of old answers had
  already changed at `d384`, 0.5–1.0% at `d512` and 0.7–0.8% at `d384-long`. Trained-copy single-hop F1 stayed at
  0.995–1.000. So a substantial restart share is likely, and the qualifier may apply.
- **[derived]** At step 1 a fresh Adam moves every trained entry by about lr = 10⁻³ whatever the gradient size
  (bias-corrected moments give |m̂/√v̂| ≈ 1). This is the fresh-optimizer shock named in co-adaptive v1.
- **[derived]** The mapping term gives 8·n·d equations for 4·d² operator unknowns, a ratio of 2n/d: 4.0 at
  d = 384 and 3.0 at d = 512 with nine copies. Both are over-determined, so headroom reduces interference without
  removing it.
- **[abstract] Mirzadeh et al. 2022** (below): wider networks forget less. That predicts less drift at `d512`.

## Prior work

Searches 2026-11-13, standard web search: "prediction churn retraining neural network Launch and Iterate Reducing
Prediction Churn Milani Fard"; "Wide Neural Networks Forget Less Catastrophically Mirzadeh width continual
learning"; "On Warm-Starting Neural Network Training Ash Adams shrink and perturb abstract". Shared notes are in
[prior work](prior-work.md).

- **Prediction churn** ([Cormier, Milani Fard, Canini and Gupta 2016](https://research.google/pubs/launch-and-iterate-reducing-prediction-churn/))
  **[abstract]**: a retrained classifier changes many individual predictions with no net change in accuracy. The
  continuation arm measures churn in this sense. Their setting is retraining a classifier on changed data, not
  continuing one model, and their remedy (regularizing towards the previous classifier) is not used here.
  **[secondary: search summary]** Later work reports churn between retrainings of the same network from
  initialization and mini-batch order alone ([Bahri and Jiang 2021](https://arxiv.org/abs/2102.05140)).
  Hypothesis drawn: continuation changes a non-zero share of answers at unchanged accuracy.
- **Width and forgetting** ([Mirzadeh et al. 2022](https://proceedings.mlr.press/v162/mirzadeh22a.html))
  **[abstract]**: width strongly reduces catastrophic forgetting; the paper studies gradient orthogonality,
  sparsity and the lazy regime as explanations. Their setting is sequential tasks, mostly without rehearsal, in
  nonlinear classifiers. Here rehearsal is exact and the shared part is a linear operator bank. Hypothesis drawn:
  `d512` drifts less. A lower drift at `d512` would not separate their explanations.
- **Warm starts** ([Ash and Adams 2020](https://arxiv.org/abs/1910.08475)) **[abstract]**: warm-started networks
  generalize worse than freshly initialized ones at similar training loss. This concerns generalization, not the
  stability of old predictions. It is context only.
- **Interleaved rehearsal** is the established baseline (co-adaptive v1's prior work). Nothing is added to it.
- **Cheaper alternatives not included:** a smaller rate for shared parameters, a saved optimizer state, and
  regularizing towards the base's predictions (the churn remedy). Each is a remedy. This run asks what the
  existing numbers mean before any remedy is tried.

**What this adds.** Nothing new as a method. It is the control the co-adaptive results ask for, with the two
alternative explanations of the review's capacity reading separated.

**Known failure modes and how the design treats them:**
- Dimension confounded with convergence at a fixed budget: the `d384-long` base.
- Change against base predictions conflates churn with introduction: the paired continuation and the cost.
- Continuation and introduction cannot share a query stream (their copies differ), so each pair carries stream
  noise. Four seeds bound it only roughly.
- The seeds are the line's own (450–453), reused. This is not a confirmation on fresh seeds.

## Computation

Sizes: q = 64 queries per update, R = 8 relations, K = 4 bases, n = 774 (introduction) or 688 (continuation).

**Per update (estimate of multiply-adds in the forward pass, not a measured FLOP count):** set codes and scores
2·q·n·d, operator application q·d², materializing the operators R·K·d². At d = 512 and n = 774 that is about
51 M + 17 M + 8 M. The backward pass is of the same order.

**Parameters:** bank and β K·d² + R·K + 1 (589,857 at d = 384; 1,048,609 at d = 512), new codes 86·d, old codes
688·d. Adam holds two moments per trained entry. All float32.

**Fits:** 36 new fits. 32 co-adaptive fits × 18,000 updates = 576,000 updates, and 4 `bce-frozen` fits × 9,000 =
36,000 updates of the new codes only. 20 saved snapshots are re-read without fitting. 132 snapshot evaluations.

**Estimate from the smoke run (4 workers sharing the CPU):** 56–71 ms per update at d = 512 and 19–28 ms at
d = 384 (17 and 25 ms alone; six workers gave no more throughput than four). About 5.3 CPU hours for `d512` and
3.2 for the two d = 384 bases, plus about 0.3 for evaluation at 5–8 s per snapshot. **About 9 CPU hours, roughly
2.3 hours on 4 workers.** Cap 6 hours. Peak RSS about 0.65 GB per worker.

**Storage:** saved states of 2.4–5.8 MB per snapshot, about 390 MB in `runs/` (not tracked). Partial checkpoints
every 2,000 updates (model, Adam moments, query-stream state) are deleted when a fit finishes.

**Selection:** none. τ_r is each base's recipe calibration (under 1 s per base).

## Scaling

- "Headroom" as a remedy means holding d/n above a ratio. Storage n·d + K·d² and work per hop d² + n·d are then
  Θ(n²), which is finding 1 of the direction review. A **held** outcome closes the fold-in question for this
  mechanism. It does not make the mechanism scale.
- Interleaved rehearsal presents 8 old queries per new one, so each introduction costs training in proportion to
  everything already known (co-adaptive v1's scaling note).
- One introduction step, as before.

## Limits

- Oracle types only; T and C′ are not read. Oracle rehearsal; detached, told-all only.
- One learning rate and fresh moments. No remedy is tested.
- `d384-long` changes base training length only. It does not test a longer-trained d = 512 base.
- `all-interleaved` and `continue-all` are not run on `d384-long`.
- Budgets are those of co-adaptive v1. `all-interleaved` was still short of placement at 18,000 updates there.

## Outputs (planned)

- Runner: `experiments/set_fold_in_headroom.py`.
- Reports: `reports/set-fold-in-headroom-v1.json.gz`, `-summary.json`, `-runtime.json`.
- Records: `runs/set-fold-in-headroom-v1/done/`; rerun the command to resume. A fit cut mid-way resumes from its
  last partial checkpoint.
- **Smoke run (`EV_SMOKE=1`, seed 450, 360 updates; 2026-11-13).** Four checks, all passed:
  1. This runner's `d384/ops-interleaved` fit reproduces co-adaptive v1's stored loss at update 360 exactly
     (0.012038369663059711).
  2. A fit cut at a partial checkpoint and resumed equals the uncut fit, tensor for tensor.
  3. This evaluator on the saved d384 states reproduces the stored oracle reads exactly: changed fraction, P1, P2
     and the single-hop change count for `ops-interleaved` and `all-interleaved` at both snapshots, and changed
     fraction, P1 and P2 for v1's `fold-in-bce`.
  4. The unmoved base changes no answer (changed fraction 0.0) on all three bases.
