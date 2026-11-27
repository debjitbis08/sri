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
