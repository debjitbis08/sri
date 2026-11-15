# Split code pressure v1 (results)

2026-11-15. Results of the [frozen contract](set-split-pressure-v1.md) at `766ed8a`. Reports:
`reports/set-split-pressure-v1.json.gz`, `-summary.json`, `-runtime.json`; states in
`runs/set-split-pressure-v1/`. A post hoc run outside the contract is in
`reports/set-split-pressure-settle-posthoc*` and is marked as such below.

Eight contexts at d = 96, seeds 464–467. `child` and `near` are taught in contexts 0–3 and never in contexts
4–7. Values are seed means with the range over seeds in brackets.

## Headline

**By the contract's readings:**

| Arm | `fits` | Withheld `child` ranked | answered | Above `dense`: ranking | answer | tables |
|---|---|---|---|---|---|---|
| `dense` (no pressure) | yes | no (1 of 4 seeds) | no | | | |
| `fixed4`, `fixed16` | no | no | no | no | no | no |
| `moved4`, `moved16` | no | no | no | no | no | no |
| `dense-reset` | yes | no (1 of 4) | no | no | no | no |
| `table-reset` | no | yes (4 of 4) | no | yes | yes | no |

- **The question is not answered "pressure was missing" by the frozen rule.** No arm both fits and is above
  `dense`.
- **Narrow operators are untested, not refuted.** None of the four narrow arms fits at d = 96 in 16,000 updates
  (taught single-hop F1 0.35–0.49), so their transfer says nothing about pressure.
- **Erasure without a fan-in limit does nothing**, as in the reader studies: `dense-reset` fits and matches
  `dense`.
- **`table-reset` is the lead.** It ranks the withheld `child` first in every seed (0.98 against 0.88) and
  answers it at 0.55 against 0.20 with the taught contexts' threshold. It fails `fits` on one relation: the
  taught `child` at the trained threshold.
- **Post hoc, the threshold:** the taught contexts leave a range of thresholds equally good, and the contract's
  tie rule took the unfavourable end. At the other end the withheld `child` is answered at 0.70–0.88 in `dense`,
  `dense-reset` and `table-reset` alike. See [the threshold and the decoder](#post-hoc-the-threshold-and-the-decoder).
- **Post hoc, with 12,000 updates after the last reset:** `table-reset` fits, and is above `dense` on the
  answer (0.43 against 0.27) and not on the ranking (0.95 against 0.90). See the
  [post hoc run](#post-hoc-more-updates-after-the-last-reset).

**What the numbers show.**

- **With no pressure, transfer inside training is mostly there as a ranking.** In `dense` the true parent is the
  top-scoring entity for 0.88 of withheld `child` queries (0.77–0.98) with only four contexts teaching `child`.
  It is not answered: F1 is 0.08 at the trained threshold and 0.20 at the taught contexts' threshold, because
  the withheld contexts score their true parent lower (−2.4 on average) than the taught contexts do.
- **No arm brings the tables closer to one arrangement.** An operator refitted from one context's table reads
  another at 0.01–0.07 in every arm. `table-reset` moves them apart.
- **Narrow operators did not make codes local.** A code uses 25–32 coordinates of 96 in the narrow arms against
  34 in `dense`.

## Transfer

Singleton queries on the withheld contexts 4–7.

| Arm | `child` ranked first | `child` F1, trained threshold | `child` F1, taught contexts' threshold | `near` ranked first | `near`: `step` neighbour only | Converse agreement, withheld tables |
|---|---|---|---|---|---|---|
| `dense` | 0.88 (0.77–0.98) | 0.08 (0.05–0.12) | 0.20 (0.08–0.29) | 0.56 (0.28–0.83) | 0.93 | 0.71 (0.60–0.77) |
| `fixed4` | 0.06 (0.04–0.10) | 0.00 | 0.03 (0.01–0.05) | 0.00 | 0.00 | 0.12 (0.08–0.15) |
| `fixed16` | 0.32 (0.23–0.40) | 0.00 | 0.09 (0.05–0.13) | 0.02 (0.00–0.08) | 0.25 | 0.41 (0.37–0.46) |
| `moved4` | 0.08 (0.06–0.12) | 0.00 | 0.03 (0.02–0.07) | 0.00 | 0.00 | 0.17 (0.11–0.25) |
| `moved16` | 0.35 (0.13–0.62) | 0.00 | 0.10 (0.04–0.17) | 0.00 (0.00–0.02) | 0.25 | 0.40 (0.22–0.55) |
| `dense-reset` | 0.93 (0.91–0.96) | 0.11 (0.04–0.23) | 0.24 (0.15–0.33) | 0.61 (0.36–0.80) | 0.92 | 0.73 (0.67–0.79) |
| `table-reset` | 0.98 (0.96–0.99) | 0.03 (0.02–0.05) | 0.55 (0.48–0.68) | 0.43 (0.06–0.98) | 0.97 | 0.79 (0.76–0.82) |

- **Paired by seed against `dense`.**
  - `table-reset`: ranking +0.12, +0.07, +0.22, −0.02; answer +0.33, +0.24, +0.44, +0.39.
  - `dense-reset`: ranking +0.06, 0.00, +0.16, −0.03; answer +0.15, +0.02, +0.15, −0.14.
- **The answer is short of the ranking because of scale.** In `dense` the mean true-parent score on a withheld
  context is −2.4 and the highest false score −4.8. The taught contexts' best threshold for `child` is −1.5 to 0.
  A threshold chosen on the withheld answers themselves would give F1 0.74–0.90 in `dense` and 0.87–0.97 in
  `table-reset`; that is a diagnostic, not a readout.
- **`near`.** In `dense` both neighbours are the two top-scoring positions for 0.56 of withheld queries, and at
  the trained threshold the `step` neighbour alone is returned in 0.93. `table-reset` varies from 0.06 to 0.98
  across seeds. No arm passes `near ranked`.
- **On the taught contexts** `child` and `near` are ranked first and answered at 1.00 with a calibrated
  threshold in `dense`, `dense-reset` and `table-reset`.

## Taught accuracy

| Arm | Single hop, taught contexts, trained threshold | Told rows, withheld contexts | Executor: single hop, calibrated | Executor: 2–4 hops, re-encoded, calibrated |
|---|---|---|---|---|
| `dense` | 0.99 (0.98–1.00) | 1.00 | 1.00 | 0.99 (0.98–1.00) |
| `fixed4` | 0.35 (0.34–0.37) | 0.61 (0.57–0.63) | 0.57 | 0.30 |
| `fixed16` | 0.46 (0.39–0.56) | 0.79 (0.66–0.92) | 0.67 | 0.43 |
| `moved4` | 0.35 (0.34–0.37) | 0.60 (0.54–0.65) | 0.58 | 0.29 |
| `moved16` | 0.49 (0.42–0.61) | 0.88 (0.75–0.97) | 0.72 | 0.46 |
| `dense-reset` | 0.98 (0.97–1.00) | 1.00 | 0.99 | 0.99 (0.98–1.00) |
| `table-reset` | 0.80 (0.78–0.86) | 1.00 (0.99–1.00) | 0.95 (0.92–0.96) | 0.93 (0.90–0.95) |

- **Narrow arms: what fits and what does not** (`moved16`, taught contexts, read from the saved states): `owns`
  and `made-in` 1.00; `parent` 0.53, `near` 0.44, `flip` 0.23, `step` 0.10, `child` 0.00. The relations that map
  a class into another class are learned. The relations that map a class into itself are not.
- **Moving connections changes little.** `moved4` equals `fixed4` (0.35), and `moved16` is 0.03 above `fixed16`.
  The final loss is 0.10–0.19 in the narrow arms against 0.05 in `dense`, and the withheld `child` ranking of
  `fixed16` and `moved16` was still rising over the last quarter of training in 6 of 8 fits.
- **`table-reset` fails `fits` on one relation.** On the taught contexts, read from the saved states: `child`
  0.10 at the trained threshold, `near` 0.89, every other relation 0.99–1.00. The taught `child` is ranked first
  at 1.00 and answered at 1.00 with a calibrated threshold (−1.75 to −3.5). It is the upward hop's score, again
  below a fixed threshold. Contexts 0–3 were the last four reset among the taught ones, 4,500–6,000 updates
  before the read.

## Tables

Contexts 0–3. "Refit" is an operator per relation fitted in closed form to context 0's table (or contexts 0 and
1) and read on contexts 2 and 3.

| Arm | Refit from one context | from two | Gram agreement (control) | Participation ratio, one table | stacked | Coordinates per code |
|---|---|---|---|---|---|---|
| `dense` | 0.06 (0.04–0.08) | 0.65 | 0.51 (0.11) | 44 | 83 | 34 |
| `fixed4` | 0.02 (0.01–0.03) | 0.20 | 0.52 (0.26) | 30 | 60 | 25 |
| `fixed16` | 0.07 (0.05–0.10) | 0.28 | 0.51 (0.22) | 33 | 65 | 31 |
| `moved4` | 0.03 (0.01–0.04) | 0.19 | 0.53 (0.27) | 31 | 63 | 28 |
| `moved16` | 0.06 (0.02–0.12) | 0.27 | 0.50 (0.20) | 35 | 68 | 32 |
| `dense-reset` | 0.04 (0.03–0.06) | 0.63 | 0.51 (0.11) | 44 | 83 | 34 |
| `table-reset` | 0.01 (0.00–0.02) | 0.12 | 0.45 (0.14) | 41 | 79 | 34 |

- **Verdict: no arm reaches `one arrangement`, and none is closer than `dense`.**
- In the narrow arms the refit reads its own tables at only 0.56–0.85, so the comparison is weak there.
- `table-reset` lowers the two-context refit from 0.65 to 0.12 and the Gram agreement from 0.51 to 0.45. Tables
  re-fitted at different times against operators that have moved agree less, not more.
- The shuffled control's agreement doubles in the narrow arms (0.20–0.27 against 0.11). Codes of one class are
  more alike there.

## Post hoc: more updates after the last reset

Outside the contract; `experiments/set_split_pressure_settle.py`, `reports/set-split-pressure-settle-posthoc*`.
Run because `table-reset` failed `fits` on the taught `child` alone, in the contexts reset last. No reading was
fixed beforehand; the contract's rules are applied as they stand.

- **Design.** `dense` and `table-reset` trained for 24,000 updates on the main run's initialisation and query
  stream, with the same 21 resets between updates 2,000 and 12,000. Every table then has at least 12,000 updates
  after its last reset. Seeds 464–467.
- **Check.** The training curve at 16,000 updates equals the main run's last point in all 8 fits.

| Read at 24,000 updates | `dense` | `table-reset` | Paired difference by seed |
|---|---|---|---|
| Taught single hop, trained threshold | 1.00 | 0.99 (0.98–1.00) | |
| Withheld `child` ranked first | 0.90 (0.79–1.00) | 0.95 (0.92–0.97) | +0.07, +0.04, +0.17, −0.08 |
| Withheld `child` F1, taught contexts' threshold | 0.27 (0.17–0.43) | 0.43 (0.36–0.47) | +0.26, +0.10, +0.30, 0.00 |
| Withheld `child` F1, trained threshold | 0.22 | 0.30 | |
| Withheld `near` ranked first | 0.48 (0.27–0.66) | 0.61 (0.34–0.92) | |
| Converse agreement, withheld tables | 0.74 (0.61–0.81) | 0.81 (0.78–0.85) | |
| Refit from one context / from two | 0.08 / 0.69 | 0.03 / 0.40 | |
| Executor: single hop / 2–4 hops | 1.00 / 1.00 | 1.00 / 1.00 | |

- **By the contract's rules, applied post hoc:** `table-reset` now `fits` (4 of 4 seeds). It is above `dense` on
  the answer (+0.16, higher in 3 of 4 seeds) and not on the ranking (+0.05, below the 0.10 margin). It is not
  `transfer ranked` (2 of 4 seeds at 0.95) and not `transfer answered`.
- **The ranking advantage shrinks once the resets stop.** In `table-reset` the withheld ranking is 0.96–0.99 at
  update 16,000 and 0.92–0.97 at 24,000, falling in 3 of 4 seeds. In `dense` it is flat or rising slowly over the
  same span (0.77–0.98 to 0.79–1.00).
- **`dense` does not catch up by training longer.** Its withheld ranking moves from 0.88 to 0.90 between 16,000
  and 24,000 updates.
- **Tables stay apart** after settling (refit from two contexts 0.40 against 0.69).
- **Reading.** With every context fitted, resetting tables during training leaves a modest gain in the withheld
  answer and a small one in the ranking. It is the only pressure tried that fits and moves transfer, and the
  size is small against the seed spread of `dense`. One seed shows no gain.

## Post hoc: the threshold and the decoder

Outside the contract; `experiments/set_split_pressure_decoder_posthoc.py`,
`reports/set-split-pressure-decoder-posthoc.json`. A read of the 20 saved states of `dense`, `dense-reset` and
`table-reset` (main run and the 24,000-update run). No training, and no reading fixed beforehand. Run because every
transfer read fails at the threshold and not at the ranking.

Three decoders, each with one threshold per relation taken from the taught contexts only: the trained score
(`bias`), the score divided by the candidate's squared norm (`norm`, the
[norm-relative decoder](set-operators-norm-decoder-v1-results.md) of the flat line), and the cosine between the
hop's output and the candidate's code.

**The taught contexts do not fix the threshold.** A range of thresholds is equally good on them (taught `child`
F1 1.00 across the range), and the withheld answer depends on where in that range the threshold sits. Withheld
`child` F1, seed mean (range):

| State | Trained score, contract's tie rule | Trained score, lowest equally good threshold | `norm`, lowest | Cosine, lowest | Empty rejection: trained score / cosine |
|---|---|---|---|---|---|
| `dense`, 16,000 | 0.20 (0.08–0.29) | 0.75 (0.70–0.86) | 0.78 (0.62–0.87) | 0.81 (0.69–0.90) | 0.75 / 0.88 |
| `dense-reset`, 16,000 | 0.24 (0.15–0.33) | 0.72 (0.62–0.82) | 0.82 (0.74–0.91) | 0.81 (0.74–0.92) | 0.75 / 0.94 |
| `table-reset`, 16,000 | 0.55 (0.48–0.68) | 0.70 (0.48–0.89) | 0.71 (0.64–0.79) | 0.70 (0.56–0.81) | 0.94 / 1.00 |
| `dense`, 24,000 | 0.27 (0.17–0.43) | 0.79 (0.71–0.88) | 0.82 (0.71–0.91) | 0.86 (0.70–0.95) | 0.72 / 0.91 |
| `table-reset`, 24,000 | 0.43 (0.36–0.47) | 0.84 (0.78–0.91) | 0.88 (0.85–0.89) | 0.88 (0.84–0.92) | 0.78 / 0.97 |

- **The contract's calibrated F1 sat at the unfavourable end.** Its tie rule took the equally good threshold
  closest to zero, which for `child` is the highest (−1.5 to 0 in `dense`, where the range starts at −3.5 to
  −4.25). The rule was fixed before the run and its numbers stand; the 0.20 is a property of that rule as much
  as of the model.
- **With the lowest threshold that keeps the taught answers exact, the withheld `child` is answered at 0.70–0.88
  in every arm**, under any of the three decoders. The rule uses no withheld answer. No arm reaches 0.90 in 3 of
  4 seeds.
- **The decoder matters less than the threshold.** At the low end the three decoders are within 0.10 of each
  other. Cosine keeps empty-answer rejection highest (0.88–1.00 against 0.72–0.94); there are two empty `child`
  queries per context, so that read is coarse.
- **The difference between arms mostly disappears at the low end** (`dense` 0.79 and `table-reset` 0.84 at
  24,000 updates). Much of `table-reset`'s advantage under the contract's rule was a narrower range of equally
  good thresholds.
- **It is direction, not norm.** People codes have the same norm on taught and withheld tables (3.0 and 3.0 in
  `dense`). The cosine between a `child` hop's output and the true parent's code is 0.96 on taught tables and
  0.56–0.66 on withheld ones (gain 0.80 against 0.50–0.59). The output points partly at the parent and at
  nothing else, which is why the parent is ranked first and scored low.
- **`near` is not helped by any decoder** (0.61–0.69 everywhere). The backward neighbour is not in the output.

## Interpretation

- **[evidence]** The transfer the reader studies had to create is partly present here with no pressure at all:
  a relation taught in four contexts is ranked right in four others. What is missing in `dense` is the score
  scale on the contexts that never trained the relation, not the relation.
- **[evidence]** Limiting the operators' fan-in at d = 96 removes the fit before it can press on anything.
  Relations inside a class are the ones lost. Moving the connections does not recover them in this budget.
- **[evidence, partly post hoc]** Re-initialising tables raises the withheld answer and the converse agreement,
  raises the ranking while the resets last, and does not make tables agree. This matches the saved-state reads: pressure that reaches the operators improves the rule
  between relations, and nothing tried presses on positions.
- **[hypothesis]** The reader result does not carry over directly because the things differ. There, one scalar
  factor had to be put on a coordinate a narrow reader could see. Here a relation inside a class has to permute
  or branch among 16 to 30 entities, which a row reading 4 or 16 random coordinates of a distributed code cannot
  do, and training did not find the local code in which it could.
- **[hypothesis]** Table resets work on the operators for the reason more contexts did: the operators are fitted
  against more distinct tables. A reset is a cheap extra context.
- **[evidence, post hoc]** The untaught converse is half formed: right in order, about 0.6 in direction. Reading
  it needs a threshold placed by the margin on the taught contexts, not a different decoder.
- **Not explained:** why `near` varies from 0.06 to 0.98 across seeds under `table-reset`.

## Limits

- **One dimension, one budget.** Narrow operators may fit at a larger d or with longer training; the two fan-in-16
  arms were still improving. The contract's own reading is that their pressure is untested here.
- **`table-reset` failed the frozen `fits` reading.** By the rule its transfer in the main run is not to be read
  as an effect of pressure. The post hoc run addresses that outside the contract, with no reading fixed
  beforehand and a gain that is small against the spread of `dense` across seeds.
- **The fan-in limit was on bank rows.** A relation's operator still reads up to 16 or 64 coordinates, and the
  decoder reads the whole code.
- **Exact copies, context told, half the contexts teaching.** Four seeds, one fixture.
- **Ranking is a weaker claim than an answer** (28 `child` queries and 16 `near` queries per context).
- **No message-passing baseline.**

## Next step

The user's. Options, not ranked by anything measured:

1. **The threshold rule.** The decoder read above found that the lowest threshold that keeps taught answers exact
   answers the withheld `child` at 0.70–0.88 with no pressure. It was found post hoc on these seeds, so it needs a
   contract with the rule fixed first, fresh seeds, and a read of what it costs on empty answers and large sets.
   What then remains is the direction of the untaught hop (cosine about 0.6), which is where pressure would have
   to act.
2. **Table resets as the pressure**, taken further: more contexts withheld, resets to the end of training with
   the read taken at a fixed distance from the last reset, and generated instances in place of copies.
3. **Narrow operators where they can fit**: larger d, a longer budget, or the fan-in limit on the relation
   operators instead of the bank. The first check is whether any narrow arm fits at all.
4. **Positions.** Nothing tried has made tables agree. If common positions are wanted, they probably have to be
   computed from a context's facts by a shared network and not fitted per context. Whether they are wanted is
   open: the transfer measured here did not need them.

## Computation

Main run (`reports/set-split-pressure-v1-runtime.json`):

- 1,182 s wall on 10 workers; summed worker CPU 11,005 s (3.1 hours), against an estimate of 1.8–2.5 CPU hours.
  AMD Ryzen 5 3600 (6 cores, 12 threads), one thread per worker, float32, CPU only.
- **Fits:** 28, totalling 448,000 updates. 15–29 ms per update with ten workers on six cores (14 ms in the smoke
  run with six). Training took 10,918 CPU seconds. The masked arms ran as dense operations and cost the same.
- **Reads:** 8 CPU seconds in all; the executor reads 78 (four tables per fit, 6,400 calibration queries each).
- **Parameters:** 102,945 trainable in every arm; live after masking 67,617 at fan-in 4 and 72,225 at fan-in 16.
- **Connections changed:** 25,344 per fit in `moved4`, 109,824 in `moved16`, 658,560 entries zeroed in
  `dense-reset`; 21 table resets in `table-reset`.
- **Work per hop if run sparsely [derived, not measured]:** at most 1,536 or 6,144 multiply-adds against 9,216.
- Peak RSS 0.35 GB per worker. 16 MB of saved states (not tracked). No fit was resumed. No selection or tuning.

Decoder read (`reports/set-split-pressure-decoder-posthoc-runtime.json`): 20 states, one process, 3.4 s wall and
3.4 CPU seconds, peak RSS 0.37 GB. No fits. Per state O(contexts × relations × thresholds × n₁ × d) for the scores.

Longer run (`reports/set-split-pressure-settle-posthoc-runtime.json`): 491 s wall on 8 workers, summed worker CPU
3,579 s (1.0 hour). 8 fits totalling 192,000 updates at 17–20 ms per update. Peak RSS 0.35 GB per worker; 4.5 MB of
saved states. No fit was resumed. No selection.
