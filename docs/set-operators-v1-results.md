# Set operators v1: results

Run 2026-11-09 under the [frozen contract](set-operators-v1.md) (SHA-256 prefix `c90c202407ae9dce`), revision
`595f07e`, clean tree. All 144 fits (36 arms × seeds 450–453), the exact construction and Stage 0 on 64 v1
checkpoints completed. Final checkpoints, no tuning. Means over seeds; seed ranges are descriptive, not confidence
intervals. Reports: `reports/set-operators-v1{.json.gz,-summary.json,-runtime.json}`.

## What happened

**Operators trained on sets compose on combinations never taught, but only when the output is pulled into the
input's format. With that pull, a linear shared bank passes every gate at d = 64, below the 86 entities, in 3 of
4 seeds.**

- **The checks hold.** The untrained exact construction scores 1.00 on every read.
- **Single hops on sets are easy; composing them is not.** `set-score` (sets in, membership loss only) learns its
  own task at d ≥ 32: single-hop set F1 0.96–1.00. Its chains still fail: held-out 2-hop F1 0.01–0.13.
- **The failure is state drift, not step error.** Fed the exact code of each intermediate set (teacher-forced),
  the same `set-score` operators compose at 0.96–1.00 on held-out types at every length. Free-running, the state
  leaves the set format: its distance from the code of the true intermediate set grows from about 5× its size at
  hop 1 to 30× at hop 2 and 190× at hop 3 (d = 32 linear).
- **The mapping loss fixes the drift.** `set-map` keeps that distance at 0.12–0.43 through three hops, and
  free-running chains then track teacher-forced ones. Composition becomes about as good as the single hop.
- **Passing arms.** `bank-set-map-linear` at d = 128 (4 of 4 seeds) and **d = 64 (3 of 4; the fourth misses only
  held-out 2-hop F1, 0.896)**. Both also pass the set-chain gate (sets of 2–8: 0.98–1.00). At d = 32 the same arm
  composes at 0.78 / 0.83 / 0.89 (held-out 2-hop / 3-hop / 4-hop) but fails acquisition (single-hop F1 0.77):
  it is limited by the step, not by composition. d = 16 fails.
- **Pair supervision is weaker than the format pull.** `set-self` (trained on v1's seven pairs) reaches held-out
  2-hop F1 0.33–0.77 and degrades with length; its state drifts like `set-score`'s.
- **The shared cleanup MLP does not help.** It matches or trails `linear`, and at d = 128 it drifts on long chains
  (4-hop F1 0.76; empty rejection 0.17).
- **The K = 4 shared bank is not the limit at d = 32.** Free matrices per relation give the same result
  (`set-map` held-out 2-hop 0.77 against 0.76 for the bank with the same cleanup).

Under the decision table this is the "passes only at d ≥ 64" row. d = 64 is below n, but entity codes there are
close to orthogonal (mean absolute off-diagonal cosine 0.06, against 0.12 at d = 32), so the pass may sit near the
enumeration regime. Capacity, optimization and the recipe are not separated; the free control rules out the bank
restriction only at d = 32.

## Acquisition and composition

Structured relations, latent free-running unless marked. "Forced" feeds the exact intermediate set code at each
hop. Mean over 4 seeds (range for the first two columns).

| Arm | Single-hop set F1 | Held-out L2 | L3 novel | L4 novel | Forced L2 / L4 | Sets 2–8, L2 | Order / identity | Residual hop 1 / 3 |
|---|---|---|---|---|---|---|---|---|
| exact d128 (untrained) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 | 1.00 | 1.00 / 1.00 | 0.00 / 0.28 |
| edge linear d32 | 0.52 (0.51–0.52) | 0.05 (0.04–0.06) | 0.09 | 0.09 | 0.85 / 0.54 | 0.12 | 0.87 / 0.00 | 7.1 / 450 |
| set-score linear d32 | 0.96 (0.95–0.98) | 0.05 (0.03–0.06) | 0.15 | 0.06 | 0.96 / 0.98 | 0.14 | 0.90 / 0.00 | 5.0 / 187 |
| set-score linear d64 | 1.00 | 0.13 (0.08–0.22) | 0.05 | 0.08 | 1.00 / 1.00 | 0.09 | 1.00 / 0.06 | 5.0 / 198 |
| set-score mlp d64 | 1.00 | 0.01 (0.00–0.03) | 0.00 | 0.00 | 1.00 / 1.00 | 0.01 | 0.72 / 0.00 | 21 / 9,911 |
| set-self linear d64 | 0.97 (0.96–0.98) | 0.45 (0.32–0.58) | 0.28 | 0.21 | 1.00 / 1.00 | 0.41 | 1.00 / 0.34 | 3.4 / 56 |
| set-self mlp d64 | 1.00 | 0.77 (0.69–0.83) | 0.59 | 0.40 | 1.00 / 1.00 | 0.65 | 1.00 / 0.64 | 8.6 / 280 |
| set-map linear d16 | 0.34 (0.32–0.36) | 0.27 (0.15–0.40) | 0.32 | 0.41 | 0.38 / 0.66 | 0.66 | 0.89 / 0.25 | 0.33 / 0.48 |
| set-map linear d32 | 0.77 (0.72–0.80) | 0.78 (0.76–0.83) | 0.83 | 0.89 | 0.82 / 0.93 | 0.87 | 1.00 / 1.00 | 0.25 / 0.43 |
| **set-map linear d64** | **0.99 (0.97–1.00)** | **0.93 (0.90–0.98)** | **0.97** | **0.99** | 0.97 / 0.99 | **0.99** | 1.00 / 1.00 | 0.12 / 0.32 |
| **set-map linear d128** | **1.00** | **0.99 (0.98–1.00)** | **0.99** | **1.00** | 1.00 / 1.00 | **1.00** | 1.00 / 1.00 | 0.19 / 0.38 |
| set-map mlp d32 | 0.74 (0.67–0.77) | 0.76 (0.75–0.76) | 0.81 | 0.85 | 0.78 / 0.92 | 0.86 | 1.00 / 1.00 | 0.27 / 0.46 |
| set-map mlp d64 | 0.92 (0.90–0.93) | 0.82 (0.80–0.84) | 0.91 | 0.90 | 0.87 / 0.98 | 0.95 | 1.00 / 1.00 | 0.22 / 0.47 |
| set-map mlp d128 | 1.00 | 0.89 (0.88–0.92) | 0.84 | 0.76 | 1.00 / 1.00 | 0.97 | 1.00 / 1.00 | 0.32 / 0.97 |
| free set-map mlp d32 | 0.79 (0.77–0.80) | 0.77 (0.76–0.79) | 0.87 | 0.93 | 0.81 / 0.96 | 0.91 | 1.00 / 1.00 | 0.18 / 0.35 |
| free set-map mlp d128 | 1.00 | 0.95 (0.92–0.98) | 0.80 | 0.63 | 1.00 / 1.00 | 0.99 | 1.00 / 0.00 | 0.31 / 0.83 |
| free set-score mlp d32 | 1.00 | 0.16 (0.09–0.28) | 0.02 | 0.01 | 1.00 / 1.00 | 0.11 | 0.98 / 0.05 | 13 / 307 |

Residual: `‖state − c(true intermediate set)‖ / ‖c(true intermediate set)‖`, free-running. Full table (all 36 arms,
trained-adjacency strata, sets of 9–16, canonical decoding, β, Gram statistics) in the summary JSON.

**Acquisition precondition** (edge fit, single-hop set F1 ≥ 0.95 and empty rejection ≥ 0.95 at sizes 0–8): met
in all seeds by `set-score` at d ≥ 64 and `set-score mlp` d32 (linear d32: 1 of 4), `set-self` at d ≥ 64 (linear
d64: 3 of 4), `set-map` linear at d ≥ 64, `set-map` mlp at d128, free `set-score` at d32 and d128, and free
`set-map` at d128. `edge` never meets it (single-hop
set F1 0.52–0.58): singleton-trained operators do not read sets.

**Composition gate:** `set-map linear d128` 4/4, `set-map linear d64` 3/4; no other arm in any seed.
**Set-chain gate** (held-out 2-hop from sets of 2–8, F1 ≥ 0.90): `set-map` linear and mlp at d ≥ 64, free
`set-map` mlp at d128 (4/4) and d32 (3/4). Sets of 9–16 (larger than trained) at d = 64 linear: 0.99.

**Empty sets.** Single-hop empty-input rejection is met wherever acquisition is. On long chains, `set-map linear`
keeps empty rejection at 0.99–1.00 (d ≥ 32); the `mlp` cleanup loses it at d = 128 (0.17 at length 4).

**Canonical decoding** (`c(S)` read without an operator) is low in every learned arm except `set-map linear d64`
(0.94 at sizes 2–8): 0.68–0.71 for `set-map` at d32 and d128, 0.18–0.20 for `set-score linear`. β settles at −2.6 to
−3.0 in `set-map`, tuned to operator outputs rather than raw sums. Decoding is not gated and does not track
composition here.

**Fixture shift.** Intermediate sets on structured singleton chains stay at size ≤ 8 (at most 8 at length 4,
trained adjacencies), and path multiplicities reach 6. So test chains do not leave the trained set-size range;
they do carry counts above 1, which `set-map linear` handles at d ≥ 64.

**Evaluation-set overlap.** 302–309 of the 686 acquisition sets per seed (44–45%) also occurred as training
inputs, almost all in the empty, singleton and small strata. Acquisition reads are therefore on fresh, not held-out,
sets. The held-out factor of the study, combination types, is unaffected.

## Stage 0 (v1 checkpoints; descriptive)

Held-out 2-hop / novel 3-hop / novel 4-hop, structured. Best-threshold F1 and oracle-size top-k are
oracle-assisted.

| v1 arm | Zero cutoff (v1) | Best threshold | Oracle-size top-k | Fully separable queries |
|---|---|---|---|---|
| bank-unit edge | 0.09 / 0.24 / 0.11 | 0.91 / 0.75 / 0.62 | 0.83 / 0.62 / 0.45 | 0.73 / 0.42 / 0.20 |
| bank-unit path | 0.47 / 0.30 / 0.25 | 0.97 / 0.89 / 0.79 | 0.94 / 0.82 / 0.68 | 0.92 / 0.67 / 0.43 |
| rescal path | 0.19 / 0.09 / 0.19 | 0.79 / 0.81 / 0.86 | 0.68 / 0.71 / 0.78 | 0.54 / 0.51 / 0.53 |
| bank-plain K4 d32 edge | 0.05 / 0.09 / 0.09 | 0.37 / 0.48 / 0.29 | 0.19 / 0.30 / 0.14 | 0.07 / 0.13 / 0.04 |
| bank-plain K4 d32 path | 0.25 / 0.11 / 0.13 | 0.74 / 0.46 / 0.45 | 0.58 / 0.29 / 0.28 | 0.44 / 0.15 / 0.10 |
| bank-whiten edge | 0.03 / 0.03 / 0.05 | 0.16 / 0.15 / 0.20 | 0.05 / 0.04 / 0.05 | 0.01 / 0.00 / 0.00 |

Only the unit-norm arm had large cutoff headroom; elsewhere ranking itself was lost, and in every arm it degrades
with length. Cosine of `M_r a` to the summed answer code after one hop is 0.00–0.17 (descriptive: v1 never trained
that format). The v1 failure was therefore mostly a lost format and, in the unit arm, a wrong cutoff; Stage 1
confirms the format part directly through the teacher-forced reads.

## Predictions against outcomes

| Prediction | Outcome |
|---|---|
| Exact construction scores 1.00 | Yes |
| Stage 0: best threshold recovers much of the unit arm, little elsewhere | Yes (unit 0.91–0.97 at 2 hops; plain 0.37–0.74) |
| Decoding near exact at d128, degrades with size at d ≤ 32 | No: decoding is low in most arms, including d128 |
| `edge` fails composition | Yes |
| `set-score` improves held-out 2-hop over `edge`, degrades with length | No improvement (0.01–0.13) |
| `set-map mlp` is the strongest arm below n | No: `set-map linear` is |
| `set-self` matches `set-map` on trained adjacencies | No: lower throughout |
| Teacher-forced exceeds free-running where drift matters | Yes, strongly for `set-score`, `set-self`, `edge` |
| Free control at d128 at least as good as bank | Mixed: better at 2 hops (0.95 vs 0.89, mlp), worse at 4 hops (0.63 vs 0.76) |

## Computation

Ryzen 5 3600, 3 workers, CPU, float32, one thread per worker. Main run 1,242 s wall, 3,659 s total worker CPU, largest
worker peak RSS 517 MiB. Smoke (separate) 41 s wall, 114 s CPU. No tuning. Each fit: 4,000 updates of 64 queries
(256,000 exposures, 22 million candidate labels). Trainable parameters, for example: bank linear d64 21,921; bank
mlp d64 38,305; free mlp d128 207,617. Per-phase times, distinct supervised queries and bytes per fit are in the
runtime JSON.

Per-hop inference cost of the passing arm is `d² = 4,096` multiply-adds at d = 64 regardless of set size, plus one
`n·d = 5,504` read at the end of the chain. Entity-level hops over cached edge scores cost `|S|·n` per hop; on this
fixture's small sets (≤ 8) that is cheaper or comparable, so no compute advantage is shown here.

## Limits

- One synthetic fixture with small, mostly functional relations and sets of at most 8 on structured chains.
- d = 64 is below n = 86 but with nearly orthogonal codes; whether the result survives at d ≪ n, or as n grows at
  fixed d, is untested. Capacity, optimization and the recipe are not separated beyond d = 32's free control.
- The mapping loss supplies the set meaning of a hop through training (contract caveat); no combination is taught.
- One untuned recipe, 4,000 updates; d = 32 `set-map` may be under-trained rather than capacity-limited.
- Acquisition reads are on fresh, partly overlapping sets.

## Next step

The user's. Candidates, not run:

1. **Scale the question**: how d must grow with n for `set-map linear` to pass (larger fixtures, several n at fixed
   relation structure), with training length checked at d = 32 to separate under-training from capacity.
2. **Rule discovery** on top of this representation (the later contract): propose `parent;parent → grandparent`
   and check it against held-out evidence about the named relation.
3. **Integration** into the dual-route testbed: logic chains carrying a set code between hops instead of a beam of
   entities, against the current walker.
