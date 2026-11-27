# Memory interface v6: nl stability probe, stage A (plan)

2026-11-27. After the [amended v6 run](memory-interface-v6.md#results-of-the-amended-run-2026-11-27), a reviewer
read the mix run's prequential logs. The user approved stage A ("yes go ahead with stage A"). The arms and readings
are mine. `experiments/memory_interface_v6_nl_stability.py`; heads only, v5's world, f = 0.8 (819 told rows).

## Why

The mix run's `nl` view learned parity and then lost it:
- Over updates 18k–24k, its prequential answer loss on parity maps was 0.007–0.062 nats per arriving row on seeds
  543–545. These rows had not been trained on, so it was putting 94–99% on the right answer **[read]**.
- At the end (48k), its untold parity maps were 0.999, 0.123 and 0.882. On seed 544 the mixture, about 0.97 `nl` on
  parity, gets told parity maps 0.086. So it stopped fitting rows it was trained on: an optimisation collapse, not
  overfitting **[read]**.
- `mix2` and `mix3` train the same `nl` learner (same init, same batches). Their logged `nl` numbers are identical,
  so `mix2`'s failure is this learner's instability **[read]**.

The log keeps only weights and prequential loss, and both freeze at the end of the stream (24k). So when the
collapse happened and why are not known. The candidates in the code:
1. **Schedule.** `P2.lr_at` holds lr 3e-3 until 90% of training. It was added in pilot 2 so escalation trials would
   not starve. v4, v5 and the general probe used cosine from update 0. The stabilisation probe saw collapses at
   near-peak lr (0.97 → 0 by 32k).
2. **Sense form.** `nl`'s code is `normalize(normalize(lin) + normalize(enc))`, pilot 2's open code, not v4's plain
   `normalize(enc)`.
3. **Crowding.** `nl` trains on all 20 relations, and `lin` already predicts the 12 linear and cond-map ones.

Stage A separates 1 and 2, with 3 as a reference. Stage B (responsibility-weighted mixture) waits for the result.

## Arms

Each fit is one `nl` view trained alone. It uses the mix run's stream, init seed and batch seed, so `nl-const`
should reproduce the mix run's `nl` up to GPU nondeterminism.

| arm | sense | schedule | loss on |
|---|---|---|---|
| `nl-const` | compound (as mix) | constant to 90%, then cosine (as mix) | all relations |
| `nl-cos` | compound | cosine from 0 | all |
| `v4-const` | plain v4 | constant to 90% | all |
| `v4-cos` | plain v4 | cosine from 0 | all |
| `nl-const-par` | compound | constant to 90% | parity relations only. **Reference only**: a rule-set restriction, not a design |

Seeds 520 (probe seed) and 544 (already read; its `nl` collapsed hardest). 10 fits. Seeds 546–547 stay unread.

Every 2,000 updates each fit records:
- told and untold reads per family;
- the prequential loss in that window;
- the training loss (mean and max), gradient norm (mean and max) and lr;
- parameter norms and the median nearest-neighbour cosine of the sense codes.

## Readings (fixed before the run)

- **Collapse:** in a fit's checkpoint reads, told parity maps reach ≥ 0.95, then later fall below 0.5. The update
  where it happens is reported.
- **`nl-const reproduces a collapse`:** a collapse on at least one seed. If not, the mix run's failure is not
  reproduced alone and the other readings say little.
- **`<arm> stable on every seed`:** no collapse, end untold parity maps ≥ 0.95 and told ≥ 0.99, on both seeds.
- **Interpretation, fixed now:**
  - `nl-cos` stable and `nl-const` not: the schedule is enough.
  - `v4-const` stable and `nl-const` not: the sense form is enough.
  - Only `v4-cos` stable: both are needed.
  - `nl-const-par` stable and `nl-const` not: crowding contributes, which supports responsibility weighting in
    stage B.
  - Nothing stable: the instability lies elsewhere. Look at the norm and gradient logs before choosing a remedy.
- **Diagnostics, no pass mark:** parity sets (the weak cell in the mix run), perm and cond reads, and the best
  checkpoint against the end value.

**Expected [hypothesis]:** `nl-const` collapses on 544 and degrades on 520 (mix run: 0.123; pilot 6: 0.798). The
collapse falls in the constant-lr phase after the stream ends (24k–43k). `nl-cos` and `v4-cos` are stable.

## Prior work

- Training at a constant high learning rate brings loss spikes and collapses. Annealing removes them: cosine
  schedules (Loshchilov and Hutter 2017), and the spike analyses of Adam training (Cohen et al. 2021 on the edge of
  stability; Molybog et al. 2023 on Adam instability) **[familiar]**. In this repo, the
  [stabilisation probe](memory-interface-v3-stabilisation-probe-results.md) saw collapses at peak lr in the same
  heads.
- Cheaper alternative: none needed. Stage A is cheap, and it is a diagnostic.

## Scaling

Same as one `kb4` view: O(T · R · B · n · K · D) for training. A checkpoint read costs two full reads, O(R · n² · K ·
D), every 2,000 updates (24 times). The mixture's scaling is unchanged by this probe.

## Computation

- 10 fits, 48,000 updates each, batch 64, d = 64, H = 64, K = 4, float32 on a GTX 1650 with 4 workers.
- Estimate: about 1–1.5 h wall. The smoke run shows 0.31 GB peak CUDA memory per fit.
- Runtime JSON: `reports/memory-interface-v6-nl-stability-runtime.json`, with per-fit wall, CPU and memory.

## Results (ran 2026-11-27)

10 fits, 3,968 s wall with 4 workers (798–1,588 s per fit; 14,257 worker CPU s; peak CUDA 0.19 GB per fit;
`reports/memory-interface-v6-nl-stability.json` and `-runtime.json`). Untold exact, at update 48,000.

| arm, seed | parity map | parity set | cond map | cond set | perm map | perm set | collapse (told parity maps) |
|---|---|---|---|---|---|---|---|
| `nl-const` 520 | 0.798 | 0.644 | 0.921 | 0.725 | 1.000 | 1.000 | 32k → 34k |
| `nl-const` 544 | 0.123 | 0.138 | 0.409 | 0.180 | 0.787 | 0.510 | 32k → 36k |
| **`nl-cos`** 520 | **0.993** | 0.793 | 0.996 | 0.945 | 1.000 | 1.000 | none |
| **`nl-cos`** 544 | **1.000** | 0.979 | 0.999 | 0.902 | 1.000 | 0.966 | none |
| `v4-const` 520 | 0.878 | 0.707 | 0.827 | 0.462 | 1.000 | 0.810 | 40k → 42k |
| `v4-const` 544 | 0.939 | 0.743 | 0.862 | 0.478 | 1.000 | 0.780 | 30k → 32k |
| `v4-cos` 520 | 0.995 | 0.727 | 0.979 | 0.829 | 1.000 | 0.956 | none |
| `v4-cos` 544 | 0.998 | 0.873 | 0.993 | 0.652 | 1.000 | 0.937 | none |
| `nl-const-par` 520 (ref) | 1.000 | 1.000 | — | — | — | — | 20k → 26k, recovered |
| `nl-const-par` 544 (ref) | 0.999 | 0.925 | — | — | — | — | 26k → 36k, recovered |

**Readings:**
- **`nl-const reproduces a collapse`: yes**, on both seeds. The end values match the mix run's `nl` view exactly
  (0.798 and 0.123), so the probe reproduces the failure.
- **`nl-cos stable on every seed`: yes. `v4-cos`: yes.** `v4-const`: no. `nl-const-par`: no (it collapses and
  recovers before the end).
- By the interpretation fixed before the run: **the schedule is enough.** The sense form is not: the plain sense
  still collapses at constant lr. Restricting the loss to parity does not stop the collapses, so crowding does not
  cause them.

**What the checkpoint logs show:**
- **The collapse is a repeating cycle, not one late event.** At constant lr every fit goes through several
  spike–collapse–recovery cycles:
  - The training loss sits near 0, then one window holds a spike (max loss 1–8, gradient norm 5–30). Told parity
    maps drop to near 0 and B's norm falls by 20–30%.
  - The fit then refits within 4k–8k updates.
  - Spikes with gradient norm above 5 land at 14k, 20k and 42k (`nl-const` 520) and at 20k, 26k, 36k and 44k (544).
    Plain `v4-const` cycles more often, five or six times.
- **The end value is the phase of the cycle when training stops.** Seed 544's last spike (44k) leaves too little
  lr-decay time to refit (told 0.085). Seed 520 is caught part-way through refitting (told 0.869).
- **The reviewer's "learned, then collapsed in the second half" is half right.** Updates 18k–24k fell in a good
  phase on 544 (told parity maps 0.80–1.00), so the prequential scores were real. But collapses also happen during
  the stream (544 at 20k), so the stream ending at 24k is not what triggers them.
- **Under cosine the cycles stop once lr falls.** The last spike is at 22k–24k (lr about 0.5–0.6 of peak). After
  that told parity maps stay at 1.000 and B's norm levels off. This is the stabilisation probe's finding again
  (collapses at near-peak lr in the same heads).
- **Prediction check:** collapses on both seeds and stable cosine arms, as expected. The prediction that the collapse
  falls after the stream (24k–43k) was wrong: the cycles start at 8k–14k.

**Diagnostics:**
- **Parity sets** remain the weak cell even when stable: `nl-cos` 0.793 / 0.979 and `v4-cos` 0.727 / 0.873. The
  parity-only reference reaches 1.000 / 0.925 despite collapses on the way, so specialisation may help sets on seed
  520. That reference also ran at constant lr, so the comparison is not clean.
- **The compound code beats the plain v4 sense under cosine** on cond sets (0.945 / 0.902 against 0.829 / 0.652) and
  perm sets. So plain v4 is not the better `nl` view here.

**What it means for the mixture.** The mix run inherited pilot 2's constant-lr schedule. `mix2` failed because its
`nl` view was caught at a bad phase of the cycle on seed 544 (and part-way on 545), not because the view cannot
learn parity. With cosine, the same view is exact on parity maps on both seeds. Stage B is therefore narrower than
first proposed:
1. `mix2` with cosine from update 0. Told rows are still streamed over the first half, where lr is still above half
   its peak.
2. The same with the view losses weighted by the mixture weights (with a floor), for parity sets.

Both at 51 and 819 on seed 520. Next step is the user's.
