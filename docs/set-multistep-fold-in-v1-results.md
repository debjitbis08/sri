# Multi-step fold-in v1 (results)

2026-11-10. Results of the [frozen contract](set-multistep-fold-in-v1.md) at `11efa2e`. Reports:
`reports/set-multistep-fold-in-v1.json.gz`, `-summary.json`, `-runtime.json`; records in
`runs/set-multistep-fold-in-v1/done/`.

## Checks

- v1's reused records (fold-in, fold-in-bce, random-code, refit-copy7; 16) hash-check, and their stored values are
  kept as they are.
- **Filter:** each seed keeps 17 of 19 length-2 types and 40 of 47 length-3 types (39 in seed 453). The excluded
  types are the `child` multiplicity chains, some `near` chains, and types with no nonempty answer.

## Headline

**Not placed, in both verdict arms.** Training the new codes on chains raises the hop gain, but not enough to lift
`parent` and `child` above τ. At the verdict budget it also slows placement.

| Arm | P1 at 2,250 | P1 at 9,000 | P2 at 9,000 | R_oracle changed (2,250 / 9,000) | Outcome |
|---|---|---|---|---|---|
| v1 `fold-in` | 0.69–0.72 | 0.69–0.72 | 0.58–0.60 | 1.6–2.0% / 2.5–3.1% | not placed |
| `multistep` | **0.34–0.37** | 0.72–0.73 | 0.62–0.64 | 1.4–2.1% / 2.2–3.0% | **not placed** |
| `multistep-oldchains` | **0.37–0.40** | 0.72–0.74 | 0.62–0.63 | 1.3–1.6% / 2.1–2.7% | **not placed** |
| `refit-copy7-multistep` | 0.57–0.69 | — | — | 6.5–7.3% | not placed (v1 refit 0.86) |

No criterion passes in any seed of the verdict arms, except T in one refit seed.

## The gain hypothesis, read directly

Projection gain of hop outputs on new people (median over single starts, forward):

| | `parent` gain | `child` gain | people code norm / trained median | `parent`/`child` true pairs above τ |
|---|---|---|---|---|
| v1 `fold-in`, 2,250 | 0.49–0.54 | 0.49–0.55 | 0.72 (seed 450) | 0 |
| `multistep`, 2,250 | 0.66–0.71 | 0.66–0.72 | **0.46** | 0 |
| `multistep`, 9,000 | 0.64–0.69 | 0.61–0.70 | 0.78 | 0–0.07 |
| `multistep-oldchains`, 9,000 | 0.64–0.69 | 0.63–0.72 | 0.79 | 0–0.04 |
| v1 `fold-in-bce`, 2,250 (placed) | 0.81–0.86 | 0.60–0.65 | 0.95 | 1.00 |

- The multi-step objective does what the number line predicts for gain. It moves `parent`/`child` gain from about
  0.5 to about 0.65–0.72 in every seed, and it reduces the opposition between the BCE and mapping gradients (cosine
  −0.08 to −0.25 against v1's −0.52 to −0.67).
- **Gain is not the binding quantity on its own.** Under the bias decoder a true score is about β + gain × ‖target‖²
  plus off-target terms. The multi-step fit first shrinks new people codes (0.46 of the trained median at 2,250
  updates) and recovers them only partly (0.78 at 9,000). With targets that small, a gain of 0.7 leaves
  `parent`/`child` scores 2–6 units below τ (seed 450: median margin −5.5 and −6.0 at 2,250, −2.0 and −3.5 at 9,000).
  The placed `fold-in-bce` codes reach τ with a `child` gain of only 0.60–0.65, because their people codes keep
  0.95 of the trained norm.
- Relations into larger-norm classes (owns, made-in, step, flip, near) pass τ under `multistep` at 9,000, as in v1.
  The failure is confined to the people-to-people relations, as before.
- **What was trained improved; what is deployed did not.** On new-copy starts, latent chains (the trained form) reach
  F1 0.80–0.85 at 9,000, against v1's 0.65–0.69. The hard re-encoding executor still fails on single hops into
  people, so deployed chains (P2 0.62–0.64) are barely above v1's.

## Retention

- `multistep-oldchains` lowers intermediate-hop intrusion slightly against `multistep` (seed 450 at 9,000: second
  hop 3.4% against 3.7%, third 8.8% against 9.8%). R_oracle's changed fraction is 2.1–2.7% against 2.2–3.0%. Both
  fail R by about 2×. At 2,250 the lower values come with unplaced codes, which have fewer large true scores to leak.
- Relative to v1 `fold-in` at 9,000 (second hop 4.2–4.6%, third 10.4–10.6%), both multi-step arms are a little
  lower. Nothing approaches the 1% criterion.

## Other reads

- **T (descriptive, since nothing is placed):** false meaningless 0.07–0.44, against v1's 0.44–0.82 at 9,000.
- **Refit:** chain training makes the rebuilding reference worse (P1 0.57–0.69 against 0.86 for v1's refit) and
  more intrusive (R 6.5–7.3% against 5%). Copy 7 sits among old copies that its chains run beside, and
  `refit-copy7-multistep` uses old-chain rehearsal from copies 0–6. Why the refit is hurt is not separated here.

## Interpretation

- **[read]** Chain training raises hop gain and reduces the BCE–mapping conflict on new codes, as the number-line
  analogy predicted. It does not place them. The remaining obstacle is the small norm of new people codes, which
  multiplies the gain in every `parent`/`child` score.
- **[read]** That matches the earlier scale study: holding new codes at their class's trained median norm, with an
  undetached mapping target, reached P1 0.86–0.99. Placement there depended on supplied class identity (the norm
  target), which is why those results are labelled "class-assisted".
- **[hypothesis]** The shrinkage comes from the detached mapping term's field, which favours small codes on the
  people trees. Chain training strengthens the BCE side but does not remove that field.
- Old-chain rehearsal moves intrusion only marginally. Retention is not close.

## Next step

The user's. The reads point to two candidates:
1. **Multi-step with a norm floor that does not use class identity:** for example a single global minimum
   norm for every new code, taken from the base's trained codes. This would separate "gain × norm" from "class
   assistance", which the scale study could not.
2. **Co-adaptive fold-in** (from the extensible-base results): let the operators and β move under rehearsal. A
   reset copy in a converged base recovered within a few hundred updates that way.

## Computation

- 1,222 s wall on 4 workers; summed worker CPU 4,867 s, against a revised estimate of about 3,700.
- **Fits:** 12, totalling 5.18 M training queries and 10.1 M hops (1.95 hops per query), at 33–59 ms per update with
  4 workers sharing the CPU. Evaluation including the added reads: 277 s over 20 snapshots.
- **v1 re-reads:** 16 records, 228 CPU s.
- The chain filter costs about 2 s per seed per task (recomputed in every task, deterministic).
- Peak RSS 0.75 GB per worker.
- **Storage:** new codes at 132 KB per snapshot.
- No selection or tuning.
