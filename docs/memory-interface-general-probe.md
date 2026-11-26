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
