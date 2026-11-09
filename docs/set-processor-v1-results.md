# Shared between-hop processor v1 (results)

2026-11-10. Results for the [contract](set-processor-v1.md); runner `experiments/set_processor.py` at ae4fd2d.
Reports:
- `reports/set-processor-v1.json.gz`: all records;
- `reports/set-processor-v1-summary.json`;
- `reports/set-processor-v1-runtime.json`.

The run used 4 seeds, 3 conditions, 5 trained arms and 4 fixed arms. All 72 tasks completed and none hit the cap.

## Headline

**No learned processor outperforms calibrated hard re-encoding in any condition.** Every trained arm is **worse** in
the two d = 256 conditions. In the d = 384 control, every arm **matches** `hard` within 0.02, but all are below it.
The untrained soft gate (`soft-init`) is the closest arm. Training its two kinds of parameter (k and τ) made it
worse.

## Verdicts

The primary value is mean nonempty F1 over novel-adjacency chains of length 4–6, averaged over the singleton, 2–8
and 9–16 starts. Values are means over 4 seeds; the gain is against `hard`.

| Arm | d256 count (main) | gain | d256 std | gain | d384 std (control) | gain |
|---|---|---|---|---|---|---|
| `hard` (baseline) | 0.954 | — | 0.946 | — | 0.995 | — |
| `latent` | 0.682 | −0.272 worse | 0.806 | −0.139 worse | 0.965 | −0.030 worse |
| `soft-init` | 0.943 | −0.011 matches | 0.933 | −0.012 matches | 0.994 | −0.001 matches |
| `soft-step` | 0.907 | −0.048 worse | 0.884 | −0.061 worse | 0.994 | −0.001 matches |
| `soft-roll` | 0.904 | −0.050 worse | 0.885 | −0.060 worse | 0.994 | −0.001 matches |
| `mlp1-step` | 0.852 | −0.103 worse | 0.889 | −0.057 worse | 0.987 | −0.009 matches |
| `mlp1-roll` | 0.841 | −0.114 worse | 0.890 | −0.055 worse | 0.985 | −0.010 matches |
| `mlp2-roll` | 0.799 | −0.156 worse | 0.894 | −0.052 worse | 0.984 | −0.012 matches |
| `forced` (reference) | 0.987 | | 0.983 | | 0.998 | |

- **Seeds.** No arm has a positive gain in any seed of any condition.
- **The worst seeds.**
  - MLPs, main condition: the per-seed gains spread widely, from −0.004 to −0.166 for `mlp1-step`.
  - Soft arms: the d256 losses come mostly from seed 450. There the learned gain k fell to 9–18, against k₀ = 40,
    and the seed's gain was about −0.16. In the other seeds it was −0.01 to −0.03.

## Where the processors lose and win (main condition, nonempty F1)

| Stratum | latent | hard | soft-init | soft-roll | mlp1-roll | mlp2-roll | forced |
|---|---|---|---|---|---|---|---|
| single, L2–3, trained adjacency | 0.92 | 0.99 | 0.98 | 0.92 | **1.00** | 0.995 | 0.99 |
| single, L2–3, novel | 0.97 | 0.99 | 0.93 | 0.81 | 0.97 | 0.98 | 1.00 |
| single, L4–6, trained | 0.69 | 0.98 | 0.90 | 0.83 | 0.93 | 0.97 | 0.99 |
| single, L4–6, novel | 0.83 | **0.99** | 0.96 | 0.85 | 0.90 | 0.90 | 1.00 |
| 2–8, L4–6, novel | 0.67 | **0.96** | 0.95 | 0.94 | 0.86 | 0.81 | 0.98 |
| 9–16, L4–6, novel | 0.56 | 0.91 | 0.92 | **0.93** | 0.76 | 0.69 | 0.98 |
| `child/child` from singletons | 0.85 | **0.99** | 0.59 | 0.11 | 0.74 | 0.85 | 0.99 |
| `child/child/child` from singletons | 0.55 | **0.97** | 0.03 | 0.00 | 0.30 | 0.53 | 0.98 |

**1. The MLPs fit the compositions they were trained on and fail to transfer.**
- On trained-adjacency chains of length 2–3 they match or beat `hard`. That covers singletons (1.00 against 0.99)
  and 2–8 sets (0.97 against 0.95).
- Their intermediate states decode exactly more often than `hard`'s on trained adjacencies (single L4–6: 1.00
  against 0.99; 9–16 L2–3: 0.91 against 0.83).
- On novel adjacencies they lose, and the loss grows with set size and length (9–16, L4–6: 0.69–0.76 against 0.91).
- On `child/child/child`, whose adjacency never precedes a processor call in training, they reach 0.30–0.53 against
  0.97.

This is the pattern the contract's prior-work section predicted: a processor that interpolates within the training
compositions and extrapolates poorly outside them.

**2. Training the soft gate hurt it.**
- Upward chains carry the loss: `child/child` went from 0.59 (`soft-init`) to 0.03–0.11.
- On 9–16 sets the trained gate gained slightly: 0.93 against 0.92 for `soft-init` and 0.91 for `hard`.
- What training changed is mostly the gain k. It fell in every d256 fit, from 40 to 22–39, and to 9–18 in seed 450,
  the seed with the large loss. A lower k makes the gates leakier. The thresholds moved little: most τ stayed within
  0.1 of calibration. The exception is seed 450's main-condition `parent`, 1.15 → 1.00.

A reading, not tested: the training loss is the code-space mapping ‖P − c(R(S))‖², not the decision. Smoothing the
gate lowers that loss on large sets at the cost of leaking low-score members on upward hops. Upward hops never
precede a processor call in training, so that cost is never seen.

**3. Hard canonicalization remains the best between-hop step tested.**
- It is within 0.07 of the `forced` reference on every novel stratum, and within 0.01 on singleton chains.
- Its remaining losses are on 9–16 sets: intermediate exactness 0.48 (main condition) and 0.37 (d256 std).
- Empty rejection on 9–16 L4–6 novel chains falls to 0.73 in d256 std; the soft and MLP arms reject better there
  (0.86–0.92). This is the one consistent advantage of the continuous arms. It comes with lower F1 on the same
  stratum for the MLPs.

## Secondary reads

**Rollout versus single-step training** (primary value, roll minus step, per seed):

| Block | d256 count | d256 std |
|---|---|---|
| soft | −0.006, −0.004, −0.000, +0.002 | −0.003, +0.006, −0.000, +0.001 |
| mlp1 | −0.009, −0.006, −0.036, +0.007 | +0.003, +0.013, −0.022, +0.012 |

Rollout training adds nothing measurable under this budget. The roll arms did see half as many single-step queries
per update.

**`mlp2-roll` minus `mlp1-roll`**, at matched arithmetic:
- d256 count: −0.016, −0.048, −0.043, −0.061;
- d256 std: −0.001, +0.012, +0.011, −0.008.

The second hidden layer does not help and hurts in the main condition.

**Recovery.** On structured chains of length 4–6, summed over 4 seeds, each cell gives the queries `hard` gets
wrong and the arm gets exactly right, then the reverse.

| Arm | singletons (104,640) | 2–8 (6,600) | 9–16 (6,600) |
|---|---|---|---|
| `soft-init` | 154 / 4,286 | 49 / 221 | 102 / 134 |
| `soft-roll` | 346 / 10,914 | 131 / 387 | 189 / 198 |
| `mlp1-roll` | 1,289 / 12,834 | 439 / 1,739 | 300 / 2,375 |
| `mlp2-roll` | 1,213 / 14,114 | 391 / 2,076 | 240 / 2,698 |
| `forced` | 1,055 / 0 | 703 / 4 | 911 / 22 |

In the main condition, every learned arm recovers some of `hard`'s errors but makes many more of its own. The
`forced` column shows what remains recoverable if every intermediate set were exact.

## Expectations recorded before the run

| Expectation | Outcome |
|---|---|
| `soft-init` will trail `hard` | It did, by about 0.01. It was closer than expected and still the closest arm. |
| Training may or may not fix that | It made it worse. |
| 4,000 updates may not close the MLPs' gap from the latent chain | They closed most of it on trained adjacencies, not on novel ones. |

## Limits

- **Single budget.** One budget (4,000 updates, lr 10⁻³), no tuning. A different objective could change the soft
  arms, for example a loss on the decision rather than on the code. That would be a new contract.
- **MLP width.** The width is matched to the gated arms' arithmetic (h = n). A narrower MLP was not tried.
- **Smoke run.** It ran before the freeze, with an earlier decoder setting; it checked mechanics only.
- **Timing.** Processor timings were taken while the controller study ran on another core.
- **Reporting detail.** The report's `intermediate_all_exact` for `forced` repeats the latent chain's value. `forced`
  has no processed intermediate state, so ignore that column.

## Computation

**Cost.**
- 72 tasks: 60 fits and 12 fixed-arm evaluations.
- 19,048 s CPU in total, 3,916 s wall on 5 workers with 1 thread each.
- Peak RSS 0.47 GB per worker.

**Fit time, mean wall per fit:**

| Arms | d256 | d384 |
|---|---|---|
| step | 270–300 s (65–72 ms per update of 128 queries) | 526–536 s |
| roll | 165–227 s (39–54 ms per update) | 377–450 s |

**Evaluation and calibration.** The fixed arms took 25–35 s per checkpoint, including calibration (about 2 s) and the
four evaluations.

**Parameters.**
- gated arms: 9;
- `mlp1`: 357,760 at d256, 533,888 at d384;
- `mlp2`: 355,290 and 532,170.

**Forward time per call**, median over seeds of the medians: batch 256, CPU float32, one thread.

| Processor | d256 | d384 |
|---|---|---|
| hop (for comparison) | 0.38 ms | 0.84 ms |
| `hard` | 2.47–2.56 ms | 4.03 ms |
| soft arms | 2.45–2.68 ms | 3.87–4.15 ms |
| MLP arms | 2.56–2.83 ms | 4.17–4.24 ms |

All processors cost about the same at matched arithmetic, about 6–7 times the hop itself at n = 688. That matches
the 2 n d against d² count.

**Scaling.** As in the contract: every processor here is O(n d) per hop. The hard step's per-hop cost is the price
of the winning arm. Bounding it at larger n would need sparse or top-k decoding (CQD-Beam style), which was not tested.

## What this settles

At these frozen codes and operators, the between-hop step should stay **calibrated hard canonicalization**. Learned
continuous processors trained on short chains do not transfer to new adjacencies, and the soft gate's own parameters
are better left at calibration than trained on the mapping loss. The one advantage seen in learned arms is better
empty rejection on long 9–16 chains at d256. It is not enough to change that choice.

Next step is the user's.
