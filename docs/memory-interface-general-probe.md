# Memory interface: general architecture probe (plan)

2026-11-26. The user asked to run "the one which is more general" of the options after the
[51-told-row diagnostic](memory-interface-small-told-diagnostic.md). This is a probe on seed 520, not a frozen
contract; design choices are mine. Read as the version that assumes least and covers most of the interface:

- a **residual nonlinear sense** rather than the linear encoder, so parity stays reachable;
- **K = 4** branches rather than 2, so the readout is not told that a set holds two answers;
- a **K-query predictor** for the snap, not the heads alone.

The architecture is fixed in advance and checked on both fixtures. If one model passes both, a fresh-seed v6
contract follows; if not, the trade-off is reported rather than tuned further on this seed.

## Why

Wave 5 found a readout that learns maps and sets from 51 told rows (`kb2-lin` exact 1.000; `kb4-lin` maps 1.000, sets
0.876), but only on a linear encoder, which cannot represent v5's parity rules at any sample size. v5's nonlinear
sense with gated heads handles every family at 819 rows (heads 1.000 / 1.000 / 0.959). The question is whether one
model gets both.

## Architecture (`experiments/memory_interface_general_probe.py`)

- **Sense.** `res-l<λ>`: E = normalize(zW + w₀ + u(z)), with u v4's two-layer ReLU encoder (P → 128 → d) and a penalty
  λ · mean over all n entities of |u(z_i)|². Unlike weight decay before normalisation (wave 2 `enc-wd`), this is not
  scale-invariant: u stays small unless the relational loss pays for it. `base`: v4's sense, normalize(u(z)), no
  penalty (ablation; wave 3 found it warps at 51 rows under a bilinear readout).
- **Heads.** Wave 5's K-branch soft-OR bilinear readout over the shared forms, K = 4, τ = 1.
- **Predictor (snap).** K = 4 bilinear queries per relation, q_rk(i) = Q_rk E_i, read against the memory keys by
  logsumexp_k(q_rk(i) · E_j + b_rk) > 0. Trained after the heads on their frozen codes, as in v4.
- **Settings.** v4's: AdamW lr 3e-3, decay 0.1 on the shared forms, branch codes and Q; none on the sense or biases;
  48,000 updates each for heads and predictor, batch 64, cosine schedule; d = 64, H = 64.

| fixture | world | told rows per relation | untold rows |
|---|---|---|---|
| `v4-51` | v4 (signed permutations; sets are unions of two) | 51 (f = 0.05) | v3's 205 per relation |
| `v5-819` | v5 (perm, parity, cond; 4 maps each; sets within a family) | 819 (f = 0.8) | v3's 205 per relation |

Arms: `res-l0.1`, `res-l0.01`, `base` on both fixtures: 6 fits. Two values of λ are run because no value is known to
suit both fixtures; choosing between them on this seed is selection, so whichever passes goes to the contract
unchanged and is confirmed there.

## Readings (fixed before the run)

Per learner (heads, snap), on untold rows:

- **`v4-51`:** `maps learn` if map exact ≥ 0.50; `sets learn` if set F1 ≥ 0.50 (references: `kb4-lin` heads 1.000 and
  0.787; v4's gated heads and MLP predictor 0.000).
- **`v5-819`:** `handles <family>` if told map exact ≥ 0.99 and untold ≥ 0.90 (v5's bar; one seed here). References:
  v5 gated heads 1.000 / 1.000 / 0.959, MLP snap 0.91 / 0.86 / 0.85 (seeds 540–542).
- **`passes both`:** maps and sets learn at `v4-51` and all three families handled at `v5-819`.

Also read: ridge map on the codes (untold perm maps), the ratio |u| / |zW + w₀| for the residual sense, top-1 and false
positives / negatives per row.

**Expected [hypothesis].** `base` handles perm at 819 but memorises at 51 rows (wave 3). The residual sense trades:
λ = 0.1 learns at 51 rows but fails parity (u suppressed; smoke runs had |u| / |linear| = 0.08 after 200 updates);
λ = 0.01 may handle parity and lose some of the 51-row result. No arm passes both is a live outcome. Cond may pass
through the branches' source terms even without u. The K-query snap behaves like the heads, since it is the same
kind of function; if so, the critic's independence must be re-measured in the contract.

## Prior work

No new web search; shared notes apply ([memorisation in learned encoders](prior-work.md#memorisation-in-learned-encoders-at-small-data-2026-11-26)).

- A linear path plus a penalised nonlinear residual is a skip connection with a penalty on the nonlinear branch's
  output, close to "wide and deep" linear-plus-nonlinear models and to group penalties that switch off a branch
  **[familiar]**. A K-query read combined by logsumexp is a max-of-linear (maxout) read **[familiar]**.
- Predicted: a single dot-product query against unit-norm keys selects one spherical cap, so a set whose answers lie
  apart cannot be isolated by one query **[derived, review]**; K queries can.
- Known failure modes: the penalty trades sample efficiency against expressivity, so one λ may not suit both fixtures;
  branch non-convergence (wave 5's failing `kb4` set relation); a K-query snap and K-branch heads of the same form
  may make the same errors, which would weaken the critic.
- Cheaper alternative: run only `v4-51`; rejected, since generality is the question.
- Adds: whether sample efficiency at 51 rows and v5's expressivity can be had in one model.

## Scaling

Heads per update O(R · K · H · d² + R · K · B · n · d) (wave 5); the sense adds O(n · (P · 128 + 128 · d + P · d))
and the penalty O(n · d). Predictor per update O(R · K · B · d² + R · K · B · n · d); storage R · K · d² (327,680
floats at R = 20, K = 4, d = 64). A snap read costs O(K · d²) per source for the queries plus O(K · n · d) against
memory, against the heads' full scoring O(R · K · H · d² + K · n · d) per relation.

## Computation

Per fit `reports/memory-interface-general-probe-<fixture>-<arm>-runtime.json` (heads, predictor and read phases);
results in the matching `.json` and `-summary.json`. Smoke: 4 runs × 200 + 200 updates, about 3 s heads and 1.2 s
predictor each, GPU peak 191 MB. Estimate: 6 fits, three at a time, about 50 min wall.

## Results (probe seed 520; one seed, selection read on untold rows)

**No arm passes both**, for either learner (`reports/memory-interface-general-probe-summary.json`). The trade-off
is the one expected: the penalty that stops the encoder warping at 51 rows also stops it learning parity at 819.

Untold rows. "maps" = map exact, "sets" = set F1; per family at `v5-819` = untold map exact (told in brackets where it
decides the reading).

| arm | learner | v4-51 maps | v4-51 sets | v5 perm | v5 parity | v5 cond | passes both |
|---|---|---|---|---|---|---|---|
| res-l0.1 | heads | 0.994 | 0.832 | 1.000 | 0.000 (told 0.000) | 1.000 | no |
| res-l0.1 | snap | 0.947 | 0.991 | 1.000 | 0.000 | 1.000 | no |
| res-l0.01 | heads | 0.968 | 0.651 | 1.000 | 0.498 (told 0.516) | 1.000 | no |
| res-l0.01 | snap | 0.928 | 0.976 | 1.000 | 0.000 | 1.000 | no |
| base | heads | 0.013 | 0.060 | 1.000 | 0.999 | 0.939 | no |
| base | snap | 0.001 | 0.049 | 1.000 | 0.195 | 0.794 | no |

References: `kb4-lin` heads at 51 rows 1.000 / 0.787; v5 gated heads 1.000 / 1.000 / 0.959 and MLP snap 0.91 / 0.86 /
0.85 (seeds 540–542).

Other reads:

- **Encoder.** Ridge map on codes (untold perm maps): 1.000 in every arm except `v4-51/base` (0.383, warped).
  |u| / |linear|: `v4-51` 0.000 (λ 0.1) and 0.002 (λ 0.01); `v5-819` 0.001 (λ 0.1) and 0.487 (λ 0.01). At λ = 0.01
  the nonlinear part stays off where the world is linear and grows where parity needs it: the property the design
  wanted. But parity is underfit there (told 0.516, top-1 0.83), not memorised, at 48,000 updates.
- **λ = 0.1** cannot fit parity's told rows at all (0.000): the nonlinear part is suppressed and parity is not
  linear in the features.
- **`base` heads** (K = 4 bilinear heads on v4's nonlinear sense) match v5's gated heads on all three families at
  819 rows, so the K-branch readout costs nothing there; the 51-row failure is the encoder's.
- **Snap at `v5-819`.** The K-query snap ranks the answer first on parity in `base` (top-1 1.000) but returns 1.9
  extra answers per row (parity) and 0.44 (cond): a threshold failure, as in `mix-lin`; untested whether told-row
  calibration repairs it. Under λ = 0.01 its parity top-1 is 0.79 with 2.5 extra answers per row. At 51 rows the
  snap is the better set learner (0.98–0.99 against the heads' 0.65–0.83) and the worse map learner, so its errors
  are not the heads' errors on this seed.

### Reading

The single architecture does not exist yet on this evidence: λ is the knob, and neither value tried satisfies both
fixtures. λ = 0.01 is the nearest arm (passes `v4-51`, perm and cond, parity half-fitted with the nonlinear part
growing), so the open question is whether parity's underfit at λ = 0.01 is a training-length limit or a penalty limit.
Answering that on seed 520 is more tuning of the probe seed; per the plan, no further arms were run.

### Computation (measured; timing in the `-runtime.json` files)

| phase | per fit (wall, s) | fits |
|---|---|---|
| heads, 48,000 updates | 1,201–1,204 | 6 |
| predictor, 48,000 updates | 919 | 6 |
| reads | 1.2–1.6 | 6 |

Fits ran three at a time on one GTX 1650 (per-fit times are under that sharing), two batches, about 71 min wall in
all; GPU peak 191 MB per fit; peak RSS 1.5 GB. Parameters: heads 284,773 (`base`) / 285,477 (residual), predictor
327,760. All 6 fits count as selection cost for any arm carried forward, on top of the 21 diagnostic fits.

### Correction after review: the penalty is scale-escapable

The plan said the penalty λ·|u|² "is not scale-invariant, unlike weight decay before normalisation". That is wrong.
E = normalize(zW + w₀ + u) is unchanged under (W, w₀, u) ↦ (cW, cw₀, cu), while the penalty falls as c², and W, w₀ are
not decayed. So the network can make the penalty nearly free by shrinking the linear path. Checkpoints show it did
this at `v5-819`, λ = 0.01: mean |zW + w₀| fell from about 8 (init: z ∈ {±1}¹⁰, W ~ N(0, 1/P)) to 0.26, with
|u| = 0.13. Over the same run u_sq_mean fell 0.26 → 0.016 while parity rose. In every other residual fit
|zW + w₀| stayed at 8.6–9.2. Two consequences:

- Parity's late climb (all-family map exact 0.67 at 32k, 0.84 at 48k updates, still rising at the end of the cosine
  schedule) is partly the time spent shrinking W.
- λ's strength is relative to |zW + w₀|². At init the λ values tried act like 0.64 and 6.4 against a unit-norm linear
  path. The 51-row passes held with the linear path at full norm, so they show nothing yet about a weaker penalty or a
  longer run.

The structural repair is E = normalize(normalize(zW + w₀) + u(z)): the linear path has unit norm by construction, so
the penalty cannot be escaped and λ means the same at every fixture. It has not been run.

The snap's failure on v5 parity (base: top-1 1.000, 1.9 extra answers per row, predictor loss flat from 24k: 0.0072 →
0.0068) is consistent with the review's second point, that Frobenius decay on each Q caps the attainable margin where
the heads' shared-basis product does not. It is not confirmed. Q's largest spectral norms are 70–103, so the cap,
if real, is on the margin against near distractors, not on scale as such.

## Wave 2 plan (user approved the modified Option A, 2026-11-26)

Same fixtures, seed 520, settings and readings as wave 1. Two changes, each measured separately:

- **Sense, arms `nres-l0.64` and `nres-l0.01`:** E = normalize(normalize(zW + w₀) + u(z)), penalty λ·mean|u|². The
  linear path is unit-norm, so the penalty cannot be escaped and λ means the same at every fixture. u's initial output
  is scaled by 1/√d. Without that, at init u was 1.2–1.5× the unit linear path in smoke runs, so the sense would start
  mostly nonlinear; in wave 1 it started near 0.2×. With it, `nres-l0.64` equals wave 1's `res-l0.01` at init (|zW + w₀|
  ≈ √d = 8, and 0.01 · 8² = 0.64) with only the escape closed. `nres-l0.01` is 64× weaker.
- **Predictor, learner `fsnap`:** trained in every wave-2 fit after the plain K-query snap, on the same frozen codes.
  Q_rk = U_rk V_rkᵀ with decay 0.1 on U and V (init scaled so UVᵀ entries match Q's 1/d). Decaying both factors is a
  nuclear-norm penalty on Q (Srebro, Rennie & Jaakkola 2005), the same kind of regulariser the heads get from their
  shared-basis product, instead of Frobenius on Q. 655,440 parameters against 327,760.

Readings are as fixed for wave 1, applied to heads, snap and fsnap. Also read: the raw linear norm |zW + w₀| (it no
longer matters to E; reported to confirm it is free), |u| / 1, and the snap's false positives per row.

**Expected [hypothesis].** Closing the escape removes a confound, not necessarily the trade-off. In wave 1, parity
fitted only after the effective penalty had fallen about 15× below its start (|zW + w₀| 8 → 0.26), so `nres-l0.64`
should pass `v4-51` and fail parity, as `res-l0.1` did. `nres-l0.01` should fit parity within 48k updates and may warp
at 51 rows (λ = 0 warps). If both fail on opposite fixtures, the trade-off is a real penalty limit at this budget, not
a training-length artefact. `fsnap` should cut the snap's extra answers on v5 parity if the Frobenius cap is the cause;
if its false positives stay near 1.9 per row on `base`-like codes, the cause is elsewhere.

**Selection cost.** 4 more fits on seed 520, on top of the 6 wave-1 and 21 diagnostic fits. An arm carried into a
contract is frozen as run here, and its result counts as selected, not confirmed.

**Computation.** Per fit: heads about 1,200 s and two predictor phases about 920 s each under three-way sharing (the
factorised predictor about 1.3–1.5× the plain one's time: two d×d products per branch). All 4 fits run at once:
estimate 70–80 min wall, GPU peak about 0.25 GB per fit.

## Wave 2 results (probe seed 520)

**No arm passes both**, for any learner (`-summary.json`). The expected trade-off held, and both arms are also worse
than wave 1's `res-l0.01` where they pass.

Untold (told in brackets where it decides the reading); `v4-51` map exact / set F1, `v5-819` map exact per family.

| arm | learner | v4-51 maps | v4-51 sets | v5 perm | v5 parity | v5 cond |
|---|---|---|---|---|---|---|
| nres-l0.64 | heads | 0.972 | 0.291 (told 0.390) | 1.000 | 0.000 (told 0.000) | 1.000 |
| nres-l0.64 | snap | 0.746 | 0.879 | 1.000 | 0.000 | 1.000 |
| nres-l0.64 | fsnap | 0.975 | 0.089 | 1.000 | 0.000 | 0.750 (told 0.750) |
| nres-l0.01 | heads | 0.611 (told 1.000) | 0.187 (told 0.858) | 1.000 | 0.609 (told 0.685) | 0.749 (told 0.862) |
| nres-l0.01 | snap | 0.544 | 0.703 | 1.000 | 0.000 | 1.000 |
| nres-l0.01 | fsnap | 0.510 | 0.098 | 1.000 | 0.701 (told 0.763) | 0.743 (told 0.796) |
| wave 1 res-l0.01 | heads | 0.968 | 0.651 | 1.000 | 0.498 (told 0.516) | 1.000 |

- **The escape is closed.** The raw linear norm stays 8.3–9.8 in every fit; |u| / 1 is 0.02 and 0.065 (λ 0.64), and
  0.28 and 0.35 (λ 0.01).
- **λ = 0.64** fails parity entirely, as predicted, and at 51 rows its heads do not fit the told set rows (told F1
  0.39), unlike wave 1's `res-l0.01` (told 0.86).
- **λ = 0.01** warps at 51 rows: told maps 1.000 but untold 0.611; told sets 0.858 but untold 0.187. At 819 rows parity
  and cond both underfit (told 0.685, 0.862; all-family told map exact still rising, 0.73 → 0.85 over the last 16k
  updates).
- **The "equal at init" claim held for the forward pass only.** `nres-l0.64` and wave 1's `res-l0.01` give the same E
  and penalty at init but trained differently. A likely cause, not tested: AdamW steps are in parameter units, so
  u's last layer, scaled by 1/√d, moves about 8× faster relative to its size, and the inner normalisation changes
  the linear path's gradients.
- **The factorised snap (`fsnap`) is not a uniform repair.** On v5 parity under λ = 0.01 it reaches 0.701 against the
  plain snap's 0.000 (false positives per row 0.32 against 5.0), so the Frobenius cap explains part of the snap's
  parity failure. But it underfits elsewhere: cond told 0.75–0.80 against the plain snap's 1.000, and at 51 rows set
  F1 0.09–0.10 against 0.70–0.88. Its loss stays above the plain snap's (v4-51, λ 0.64: 0.017 against 0.004).

### Reading

Across both waves, no fixed penalty serves both fixtures: a penalty strong enough to stop the 51-row warp blocks
parity, and one weak enough for parity warps at 51 rows. The best combined arm, wave 1's `res-l0.01`, is the one whose
penalty was escapable. It kept full strength at 51 rows (the linear norm stayed at 9) and relaxed about 15× at 819
rows, where parity paid for it. That suggests the useful property is a penalty that adapts to how much the data pays
for nonlinearity, but this is one seed and an accident of the design, not a tested mechanism. Two waves of selection
on seed 520 is where the plan said to stop.

### Wave 2 computation (measured; `-runtime.json`)

| phase | per fit (wall, s) | fits |
|---|---|---|
| heads, 48,000 updates | 1,628–1,630 | 4 |
| plain predictor, 48,000 updates | about 1,225 | 4 |
| factorised predictor, 48,000 updates | 1,311–1,313 | 4 |

Four fits at once on one GTX 1650 (times under four-way sharing), about 70 min wall; GPU peak 196 MB per fit; peak RSS
1.55 GB. Factorised predictor 655,440 parameters. Selection cost on seed 520 is now 10 probe fits plus 21 diagnostic
fits.
