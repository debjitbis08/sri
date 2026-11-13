# Fold-in headroom and continuation control v1 (results)

2026-11-14. Results of the [frozen contract](set-fold-in-headroom-v1.md) at `467f4f7`. Reports:
`reports/set-fold-in-headroom-v1.json.gz`, `-summary.json`, `-runtime.json`; records and saved states in
`runs/set-fold-in-headroom-v1/`. A post hoc read on the saved states, outside the contract, is in
`reports/set-fold-in-headroom-posthoc.json` and is marked as such below.

## Headline

**By the contract's readings: source of the change at d = 384 is "mixed", and headroom is "neither".** No base
meets the 1% bar with the operators moving.

**The bar itself is the reason.** Restarting training with no new copy changes about 1% of old answers at every
base. Most of those answers were already wrong.

**Post hoc, counting only right answers that become wrong:** co-adaptive fold-in damages 1.2–1.9% of old answers
at d = 384 and 0.14–0.32% at d = 512, where the old suite ends with fewer errors than the base had.

| Base | Arm (verdict snapshot) | P1 new | Changed | Continuation | Introduction cost | Level |
|---|---|---|---|---|---|---|
| `d384` | `ops-interleaved` (re-read) | 0.982–0.995 | 2.19–3.10% | 1.13–1.46% | 0.73–1.64% | placed, with interference |
| `d512` | `ops-interleaved` | 0.997–0.998 | 1.24–1.45% | 0.75–1.13% | 0.16–0.69% | placed, with interference |
| `d384-long` | `ops-interleaved` | 0.949–0.963 | 1.50–1.91% | 0.93–1.18% | 0.32–0.98% | not placed |
| `d384` | `all-interleaved` (re-read) | 0.944–0.948 | 1.66–1.72% | 1.51–1.65% | 0.01–0.15% | not placed |
| `d512` | `all-interleaved` | 0.987–0.998 | 1.47–1.54% | 1.49–1.56% | −0.06 to 0.04% | placed, with interference |

Ranges are over seeds 450–453. "Changed" is the fraction of unaffected old queries (30,416) whose answer differs
from the base's original prediction. "Continuation" is the same fraction in the paired arm with no new copy.

## The contract's readings

**A. Source of the change at `d384`: mixed.** The continuation's share of `ops-interleaved`'s change is 0.47,
0.67, 0.41 and 0.52. Two seeds reach 0.5, and the rule needs three.

**B. Headroom: neither.** `ops-interleaved` is placed with interference on `d512` (R fails in 4 of 4 seeds) and
not placed on `d384-long`.
- On `d384-long` the new copy reaches P1 0.949–0.963 against 0.995–0.998 on the trained copies, so it fails the
  clause that the new copy be within 0.03 of them, and one seed is under 0.95.

**Qualifier.** `continue-ops` alone exceeds 1% in 4 of 4 seeds on `d384`, in 1 of 4 on `d512` and in 2 of 4 on
`d384-long`. So on `d384` the bar cannot be met by any procedure that restarts training at this rate, and the
introduction cost is the number to read: 0.73–1.64% at d = 384, 0.16–0.69% at d = 512, 0.32–0.98% on the
longer-trained base.

**Frozen operators.** `bce-frozen` at 2,250 updates is placed with interference on both `d384` (changed
1.51–2.20%) and `d512` (1.28–1.65%).

## What the continuation shows

All **[read]**.

- **The change arrives early and then stops growing.** `continue-ops` at 2,000 and 16,000 updates: 0.98–1.98%
  and 1.13–1.46% (`d384`); 0.87–0.92% and 0.75–1.13% (`d512`); 0.95–1.06% and 0.93–1.18% (`d384-long`).
- **The operators keep moving meanwhile.** The largest relative change in an operator goes from 0.15–0.16 to
  0.39–0.63 on `d384`, and from 0.17–0.19 to 0.39–0.57 on `d512`. On `d384-long` it is 0.08–0.09, then 0.12–0.15.
  The changed fraction does not follow it.
- **Accuracy on the trained copies does not move.** Single-hop F1 stays at 0.989–0.996 (`d384`), 0.999–1.000
  (`d512`) and 0.996–0.999 (`d384-long`).
- **Training every parameter churns more, at either dimension.** `continue-all` changes 1.51–1.65% (`d384`) and
  1.49–1.56% (`d512`). Old codes move by a median 36%.
- **With every parameter moving, the copy adds nothing to the change.** `all-interleaved` minus `continue-all` is
  0.01–0.15% on `d384` and −0.06 to 0.04% on `d512`. On `d512` it also places the copy (P1 0.987–0.998), which
  it just missed on `d384`.

This is prediction churn in the sense of the contract's prior work: individual answers change at unchanged
accuracy.

## Post hoc: which answers change, and in which direction

Not part of the contract. A read on the saved states (`experiments/set_fold_in_headroom_posthoc.py`), made
after the results above were seen. No threshold was set in advance, so the numbers are descriptive.

**Direction.** Unaffected old queries, hops and chains together (30,416). "Wrong" means the predicted set
differs from the true answer.

| Base | State | Wrong in base | Right → wrong | Wrong → right | Wrong after |
|---|---|---|---|---|---|
| `d384` | `continue-ops` 16,000 | 724–833 | 0.36–0.73% | 46–83 | 798–988 |
| `d384` | `ops-interleaved` 18,000 | | **1.17–1.88%** | 74–123 | 1,000–1,232 |
| `d384` | `continue-all` 16,000 | | 0.26–0.53% | 38–70 | 826–841 |
| `d384` | `all-interleaved` 18,000 | | 0.24–0.52% | 29–72 | 835–854 |
| `d512` | `continue-ops` 16,000 | 673–695 | 0.07–0.31% | 95–115 | 594–661 |
| `d512` | `ops-interleaved` 18,000 | | **0.14–0.32%** | 131–145 | 587–651 |
| `d512` | `continue-all` 16,000 | | 0.43–0.51% | 18–23 | 796–819 |
| `d512` | `all-interleaved` 18,000 | | 0.36–0.46% | 17–23 | 781–807 |
| `d384-long` | `continue-ops` 16,000 | 902–956 | 0.07–0.15% | 21–51 | 894–952 |
| `d384-long` | `ops-interleaved` 18,000 | | 0.19–0.53% | 31–61 | 960–1,023 |

- **Most changed answers were already wrong.** In `continue-ops` on `d512`, 73–92% of the changed answers were
  wrong in the base, mostly chains. On `d384` it is 50–68%.
- **At d = 512, co-adaptive fold-in leaves the old suite better than the base.** Errors fall from 673–695 to
  587–651, with the ninth copy placed (P1 0.997–0.998, P2 0.992–0.995). Right answers lost: 43–96 of 30,416.
- **At d = 384 it does real damage.** Right answers lost: 357–571. Errors rise from 724–833 to 1,000–1,232.
- **Moving the old codes costs chains at either dimension.** Both `all-*` arms end with more errors than the
  base (92 to 136 more on `d512`), with or without the copy.
- **The longer-trained base starts with more errors on this suite** (902–956) than the 16,000-update base at the
  same dimension, although its single-hop margins are larger. β is about −35 against −8.4, and code norms are
  about twice as large.

**Overlap.** The same queries change with and without the copy.

| Pair | `d384` | `d512` | `d384-long` |
|---|---|---|---|
| Of `continue-ops`'s changes, share also changed in `ops-interleaved` | 0.82–0.97 | 0.80–0.96 | 0.84–0.94 |
| Of `continue-all`'s changes, share also changed in `all-interleaved` | 0.81–0.89 | 0.85–0.89 | |
| Of `continue-ops`'s changes at 2,000, share still changed at 16,000 | 0.54–0.80 | 0.77–0.94 | 0.72–0.83 |
| Of `continue-ops`'s changes, share also changed in `continue-all` | 0.42–0.59 | 0.55–0.67 | |

The pairs in the first two rows use different query streams, so the overlap is not produced by shared data.

**Frozen operators to 9,000 updates.** The contract ran `bce-frozen` to 9,000 only on `d512`. The d = 384
counterpart was added here on v1's streams. Its codes at 2,250 equal v1's saved codes in all four seeds.

| Base | Updates | P1 new | Changed | R (oracle) | Right → wrong |
|---|---|---|---|---|---|
| `d384` | 2,250 (v1) | 0.980–0.994 | 1.51–2.20% | 0 of 4 | 0.52–0.79% |
| `d384` | 9,000 (added) | 0.986–0.989 | 1.06–1.57% | 0 of 4 | 0.24–0.46% |
| `d512` | 2,250 | 0.994–0.998 | 1.28–1.65% | 0 of 4 | 0.40–0.65% |
| `d512` | 9,000 | 0.988–0.991 | 0.90–0.96% | **4 of 4** | 0.22–0.25% |

- With frozen operators every change is a new entity entering an old answer. Nothing is restarted, so there is
  no churn in this arm.
- `d512` at 9,000 updates passes P1, P2 (0.994–0.995) and the oracle part of R in all four seeds. It is the first
  fold-in variant in the line to do so. It is an extended read, not the contract's verdict snapshot, and the
  margin under the bar is small.
- Most of the remaining changes are chains the base already had wrong (198–224 of 265–287 changed chains).

## Interpretation

- **[read]** About 1% of old answers change when training restarts, with no copy, at all three bases. The change
  is in place by 2,000 updates, and 80–97% of it recurs when the copy is added.
- **[read]** Under the contract's rule the review's load reading is not confirmed: R fails on `d512`.
- **[read: post hoc]** In right answers lost, the picture is different. Co-adaptive fold-in costs 1.2–1.9% at
  d = 384 and 0.14–0.32% at d = 512, and frozen-operator fold-in passes the bar at d = 512 and not at d = 384
  with the same 9,000 updates.
- **[hypothesis]** Both readings fit the review's finding 2 in a weaker form: load decides how much introduction
  damages, and the "1–3% changed" that every earlier variant showed was partly churn among answers near the
  threshold. The share that was churn is about half at d = 384 in the co-adaptive arm.
- **[read]** Longer base training at d = 384 does not do what more dimensions do. The copy is not placed in the
  same budget, and the introduction cost is 0.32–0.98%.
- **[hypothesis]** The longer-trained base may be harder to extend because its scores are on a larger scale
  (β near −35), so new codes need more updates to cross the thresholds. P1 was still rising: 0.21–0.23 at 2,250
  and 0.95–0.96 at 18,000. No arm tests this.
- **[derived]** The churn is not specific to fold-in. Any study that moves shared parameters and scores change
  against earlier predictions will read about 1% here before anything is introduced.

## What this leaves

- **R as defined cannot be used once shared parameters move.** A replacement would count right answers lost and
  net errors against a continuation. Choosing one is the user's decision; the post hoc numbers above were not
  thresholded.
- **Fold-in with headroom works in the damage sense, at the price of dimension.** d/n after the ninth copy is
  0.66 on `d512` and 0.50 on `d384`. Holding d/n keeps storage and work per hop at Θ(n²), as the contract's
  scaling section states. This run does not change the direction review's finding 1.
- **Not tested:** type transfer (T and C′; no gates for the new bases), a second introduction step, a smaller
  rate or a kept optimizer state, and a longer-trained d = 512 base.

## Limits

- Seeds 450–453 are the line's own, reused. Four seeds.
- The post hoc reads and the added d = 384 frozen fit were chosen after the contract's results were seen.
- Oracle types only. R here is the oracle part of v1's R.
- Continuation and introduction use different query streams.
- `all-interleaved` and `continue-all` were not run on `d384-long`.

## Next step

The user's. Candidates:
1. A checkpoint document for the set-operator line, as the direction review's A1 proposes, with this run as the
   close of fold-in.
2. A decision on the retention measure, if fold-in is taken further.
3. The direction review's B1, with the design questions in [split code prior work](split-code-prior-work.md).

## Computation

Main run (`reports/set-fold-in-headroom-v1-runtime.json`):

- 7,873 s wall on 4 workers; summed worker CPU 31,443 s (8.7 hours), against an estimate of about 9 CPU hours
  and 2.3 hours wall. AMD Ryzen 5 3600, one thread per worker, float32, CPU only.
- **Fits:** 36, totalling 612,000 updates. Per update with 4 workers sharing the CPU: 55–59 ms (`continue-ops`),
  67–68 ms (`ops-interleaved`), 69–72 ms (`continue-all`) and 75–77 ms (`all-interleaved`) at d = 512; 28–32,
  37–38 and 38–42 ms at d = 384; 20–23 ms for `bce-frozen` (new codes only).
- **Trainable parameters:** 589,857 to 854,049 at d = 384 and 1,048,609 to 1,444,897 at d = 512; 44,032 for
  `bce-frozen`.
- **Evaluation:** 132 snapshots, 5–12 s each. 20 of them are re-reads of saved states, which reproduced the stored
  changed fraction, P1, P2 and single-hop change counts exactly in all four seeds.
- Peak RSS 0.70 GB per worker.
- **Storage:** 373 MB of saved states in `runs/` (not tracked). No fit was resumed, so no partial checkpoint was
  used.
- No selection.

Post hoc (`reports/set-fold-in-headroom-posthoc-runtime.json`): 311 s wall in all. 64 saved states read with no
fitting, and 4 added fits of 9,000 updates on the new codes only (36,000 updates, 177 s wall on 4 workers).
Peak RSS 0.74 GB. No selection.
