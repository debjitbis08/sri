# Co-adaptive fold-in v1 (results)

2026-11-11. Results of the [frozen contract](set-coadaptive-fold-in-v1.md) at `98ca39d`. Reports:
`reports/set-coadaptive-fold-in-v1.json.gz`, `-summary.json`, `-runtime.json`; records and saved states in
`runs/set-coadaptive-fold-in-v1/`.

## Headline

**Letting the operators move places the new copy. The old answers then drift.**

| Arm (verdict snapshot) | P1 new | P2 new | P1 on trained copies | R_oracle changed | Outcome |
|---|---|---|---|---|---|
| v1 `fold-in` (frozen) | 0.69–0.72 | 0.59–0.65 | 0.993–0.999 | 1.6–2.0% | not placed |
| `ops-interleaved` (18,000) | **0.98–0.995** | 0.95–0.99 | 0.977–0.990 | 2.2–3.1% | **placed, with interference** |
| `ops-v1replay` (2,250) | 0.88–0.90 | 0.80–0.82 | 0.93–0.97 | 3.9–6.8% | **not placed** |
| `ops-v1replay` (9,000, extended) | 0.96–0.99 | 0.93–0.99 | **0.78–0.83** | **18–25%** | placed, with interference |
| `all-interleaved` (18,000, reference) | 0.944–0.948 | 0.88–0.89 | 0.998–0.999 | **1.7%** | not placed (just under 0.95) |

T fails in every arm and seed (false meaningless 0.04–0.46). C′ fails everywhere.

## What moved and what broke

**Placement follows co-adaptation.** With the operators training, `parent` gain on new people reaches 0.95–1.00
and `child` 0.79–0.89, and true pairs are above τ (`ops-interleaved`: `parent` 1.00 and `child` 0.86–1.00 of
single starts). The frozen-operator arms could not get there.

**The operators move a lot.** The largest relative change in a materialized M_r is 0.53–0.74 in `ops-interleaved`
and 0.65–0.79 in `all-interleaved`. β shifts by −1.0 to −1.2 (`ops-interleaved`) and by about −4.9
(`all-interleaved`, where old codes also move by a median 45%). The system after the fit is not the base with a
copy added. It is a substantially re-fitted system.

**Old answers change by drift, not intrusion.** Among unaffected old queries that changed (`ops-interleaved`):
- single hops: 107–141 of 12,288 changed, and **0–2** of those contain a new entity;
- chains: 427–632 drift-only changes against 133–217 with a new entity.

In frozen fold-in, the leaks came from new entities entering intermediate sets. Here the operators' own movement
dominates.

**Interleaving is what keeps drift bounded.** `ops-v1replay` (1 old query in 9) places faster per update but
damages the trained copies. Their single-hop F1 falls to 0.78–0.83, and 18–25% of unaffected old answers change by
9,000 updates. Chain F1 on the old suite drops 0.12–0.22. This is the catastrophic interference that focused
training predicts in complementary-learning-systems terms. Uniform interleaving holds trained-copy F1 at
0.977–0.99. Letting old codes move as well (`all-interleaved`) holds it at 0.998–0.999 and gives the lowest
changed fraction (1.7%). Its new copy is not quite placed by 18,000 updates: P1 is 0.944–0.948, and `child` true
pairs are above τ for only 0.36–0.39 of starts.

## A missing control

R compares with the base's original predictions. Every arm restarts training with fresh Adam moments at lr 10⁻³,
and that alone may move the operators and change old answers, with or without a new copy. **The run has no
continuation without a new copy**, so the share of drift caused by introducing the copy is unknown. That control
would be the same interleaved continuation on the 8 old copies only, for the same number of updates. It is the
first thing to run before reading the drift as the cost of introduction.

## Type transfer

T fails in all arms. The frozen gates read response profiles computed with the moved operators, standardized by
the moved system's statistics. False meaningless on new-copy starts is 0.17–0.46 in `ops-interleaved` and
0.04–0.26 in `all-interleaved`. The gates were trained on the base's operator geometry, which has moved by more
than half in some relations. A system that moves its operators would need its type reader to move with it.

## Interpretation

- **[read]** In this model, placement of a new copy needs the operators to adapt. Every frozen-operator variant
  failed: v1's loss, chains, and every reset base. Every operator-moving variant places, given enough new-copy
  exposure.
- **[read]** The price is drift in old answers, through the operators. Under uniform interleaving it is 2.2–3.1% of
  unaffected old queries, and 1.7% when old codes move too. Focused training (1/9 replay) costs an order of
  magnitude more.
- **[hypothesis]** Some or all of the remaining drift may come from restarting the optimizer rather than from the
  copy. The continuation control above separates this.
- In complementary-learning-systems terms, `all-interleaved` is consolidation: the whole cortex retrains,
  interleaved with old items. It keeps old knowledge best, but it is the slowest to place the new copy. It also
  costs a full re-fit for every introduction step.

## Next step

The user's. Candidates the reads point to:
1. **Continuation control:** the same interleaved runs without the ninth copy, to measure drift from restarting
   the optimizer. This is cheap and needed before anything else.
2. **Smaller step for shared parameters** (for example lr 10⁻⁴ on the operators and β), or a warm optimizer state,
   to trade placement speed for drift.
3. **Selective rehearsal (SWIL)** to cut the 8:1 rehearsal cost, once drift is understood.

## Computation

- 3,106 s wall on 4 workers; summed worker CPU 12,173 s, against a revised estimate of about 9,900.
- **Fits:** 12, totalling 180,000 updates at 55–71 ms per update with 4 workers sharing the CPU. Trainable
  parameters: 622,881 (`ops-*`) and 887,073 (`all-interleaved`).
- **Evaluation:** 22–38 s per fit, for 2 snapshots each.
- Peak RSS 0.77 GB per worker.
- **Storage:** saved states of 2.5–3.6 MB per snapshot (24 snapshots), in `runs/`.
- No selection.
