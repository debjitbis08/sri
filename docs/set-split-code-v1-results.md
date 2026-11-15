# Split code v1 (results)

2026-11-14. Results of the [frozen contract](set-split-code-v1.md) at `b04733c`. Reports:
`reports/set-split-code-v1.json.gz`, `-summary.json`, `-runtime.json`; records and saved states in
`runs/set-split-code-v1/`. A post hoc run at matched exposure per context, outside the contract, is in
`reports/set-split-code-exposure-posthoc.json` and is marked as such below.

Later reads of the saved states (2026-11-15, no training) are in a
[separate note](set-split-code-states-posthoc.md). They qualify readings C and D: the untold converse is ranked
first and scored below the threshold, and a new context composes under the deployed executor.

## Headline

**By the contract's readings:**

| Reading | Verdict | Expected |
|---|---|---|
| A. Dimension | `undefined`: no grid dimension passes at s ≥ 8. d\* is 48, 64 and 96 at s = 1, 2 and 4 | `constant` |
| B. Shared positions | `not shared`: 0 of 4 seeds at every s | uncertain |
| C. New context | `not placed` at 2,250 updates and `single hops` at 9,000, at every s | `single hops` or `placed` at 9,000 |
| D. Untold facts | `not supplied`, on the fitted table and on the snapped one, at every s | `not supplied` on the fitted table |

**What the numbers show.**

- **The split cuts the dimension a great deal, and does not make it constant.** At 8 contexts and d = 64,
  single-hop set F1 is 0.955 for `split` against 0.275 for `flat` on the same queries. `split` at d = 96 reads
  like `flat` at d = 256 (single hops 0.994 against 0.988, held-out 2-hop 0.88 against 0.89). But the passing
  dimension rises from 48 to 64 to 96 as contexts go from 1 to 2 to 4, in one budget of 16,000 updates.
- **From 8 to 64 contexts, at equal exposure per context, the values hardly move at d = 96.** Single-hop set F1 is
  0.994, 0.985 and 0.985 at s = 8, 16 and 64 (688 to 5,504 entities). Held-out 2-hop falls from 0.88 to 0.80.
- **What fails is the upward hop.** At d = 96 every relation but `child` is at 0.99 or above at every s, and
  `child` is at 0.84–0.94 for s ≥ 8.
- **The tables are not one set of positions.** A new context's table, fitted with membership loss alone, answers
  all of its told single hops exactly by 9,000 updates (by 4,500 for s ≤ 16) and does not compose: held-out 2-hop
  0.39–0.86 on the new context against 0.54–1.00 on the trained ones, and identity fails at s ≤ 8.
- **Post hoc, at matched exposure per context:** eight times the updates do not bring back the
  one-context dimension. At s = 8, d = 64 single hops go from 0.955 to 0.98 and level off by 32,000 updates, and
  no seed passes the gate at 128,000. s = 2 at d = 48 still fails at 32,000. Low exposure lowers the values
  at s = 8 and is not why the dimension rises.

## A. Dimension

Seed means over seeds 460–463. Each cell: single-hop set F1 / held-out 2-hop F1, and the number of seeds passing
the whole gate. **Bold** cells pass on seed means.

| s (entities) | Updates | d = 24 | d = 32 | d = 48 | d = 64 | d = 96 | d\* |
|---|---|---|---|---|---|---|---|
| 1 (86) | 16,000 | 0.79 / 0.82, 0 | 0.93 / 0.89, 0 | **1.00 / 1.00, 4** | **1.00 / 1.00, 4** | **1.00 / 1.00, 4** | 48 |
| 2 (172) | 16,000 | 0.69 / 0.69, 0 | 0.82 / 0.82, 0 | 0.96 / 0.88, 0 | **1.00 / 0.99, 4** | **1.00 / 1.00, 4** | 64 |
| 4 (344) | 16,000 | 0.47 / 0.29, 0 | 0.69 / 0.67, 0 | 0.88 / 0.83, 0 | 0.99 / 0.90, 0 | **1.00 / 0.97, 3** | 96 |
| 8 (688) | 16,000 | 0.35 / 0.08, 0 | 0.52 / 0.43, 0 | 0.77 / 0.67, 0 | 0.96 / 0.80, 0 | 0.99 / 0.88, 0 | none |
| 16 (1,376) | 32,000 | 0.34 / 0.02, 0 | 0.48 / 0.22, 0 | 0.68 / 0.39, 0 | 0.90 / 0.69, 0 | 0.99 / 0.84, 0 | none |
| 64 (5,504) | 128,000 | 0.37 / 0.05, 0 | 0.47 / 0.11, 0 | 0.68 / 0.17, 0 | 0.92 / 0.64, 0 | 0.99 / 0.80, 0 | none |

- **Verdict: `undefined`.** The expectation `constant` is not met: d\* is defined at s = 1, 2 and 4 and rises one
  grid step each time.
- **Nearest misses.** s = 4, d = 64 fails only empty-answer rejection on trained-adjacent 3- and 4-hop chains
  (0.93 and 0.89 against 0.95). s = 8, d = 96 fails only held-out 2-hop (0.882 against 0.90). s = 16 and 64 at d = 96
  fail 4 and 5 checks, all on held-out 2-hop and chains; single hops, order and identity pass.
- **Budget.** Of the 15 failing cells at s ≥ 4 and d ≥ 32, 13 were still improving in at least 3 of 4 seeds
  (singleton single-hop F1 on context 0 rose by more than 0.01 over the last quarter of training). The exceptions
  are s = 8 and s = 64 at d = 96 (1 of 4 each). Exposure per context is 16,000/s updates for s ≤ 8, so the rise
  of d\* from s = 1 to 8 is confounded with an eightfold fall in exposure. From s = 8 to 64 exposure per context
  is held at 2,000 updates. The [post hoc run](#post-hoc-matched-exposure-per-context) removes the confound for
  s ≤ 8.

**Against `flat`**, on the same queries (single-hop set F1 / held-out 2-hop F1, seeds passing):

| Cell | `flat` | `split` at the same s |
|---|---|---|
| s = 2, d = 64 | 0.98 / 0.87, 0 | 1.00 / 0.99, 4 |
| s = 4, d = 64 | 0.70 / 0.71, 0 | 0.99 / 0.90, 0 |
| s = 8, d = 64 | 0.28 / 0.06, 0 | 0.96 / 0.80, 0 |
| s = 8, d = 256 | 0.99 / 0.89, 1 | d = 96: 0.99 / 0.88, 0 |
| s = 8, d = 384 | 1.00 / 0.98, 4 | not run above d = 96 |

- `flat` at s = 8, d = 64 fails as expected. `flat` passes at d = 384 and fails at d = 256 on held-out 2-hop
  only, as in scaling v1 with `likes`.
- At s = 8 `split` at d = 96 holds 102,945 parameters (70 per fact) and `flat` at d = 384 holds 854,049 (580 per
  fact). `split` at d = 96 does not pass the gate, so these are not parameters at equal accuracy.

**Per relation** (singleton single-hop F1, mean over seeds and evaluated contexts):

| Arm, d | s | `parent` | `child` | `owns` | `made-in` | `step` | `flip` | `near` |
|---|---|---|---|---|---|---|---|---|
| `split`, 64 | 4 | 1.00 | 0.92 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| `split`, 64 | 8 | 1.00 | 0.59 | 1.00 | 1.00 | 0.99 | 1.00 | 0.98 |
| `split`, 64 | 16 | 1.00 | 0.42 | 1.00 | 1.00 | 0.56 | 0.99 | 0.95 |
| `split`, 64 | 64 | 0.89 | 0.62 | 1.00 | 1.00 | 0.78 | 0.97 | 0.90 |
| `split`, 96 | 8 | 1.00 | 0.94 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| `split`, 96 | 16 | 1.00 | 0.84 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| `split`, 96 | 64 | 0.99 | 0.88 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 |
| `flat`, 64 | 8 | 0.07 | 0.00 | 0.00 | 0.11 | 0.00 | 0.00 | 0.00 |
| `flat`, 256 | 8 | 1.00 | 0.85 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

- The singleton upward hop (`child`, from one entity to its parent) is the first to fail in both arms. It is the
  same hop that failed at copies8, d = 256 in the flat line, where the correct parent ranked first and scored
  below the threshold ([upward-hop diagnostic](set-operators-upward-posthoc.md)). Whether that is the mechanism
  here was not read.
- At d = 48 the pattern is different: at s = 64 `child` is at 0.82 and `step`, `flip` and `near` are at 0.00–0.17.

## B. Shared positions

At d = 64, means over seeds. The nearest-position map sends each row of one context's table to its nearest row
in the next context's table.

| s | Facts preserved by the map | Distinct images | Snapped table: edge F1 | Snapped: single-hop set F1 | Seeds shared |
|---|---|---|---|---|---|
| 2 | 0.18 | 0.58 | 0.08–0.27 | 0.11–0.30 | 0 / 4 |
| 4 | 0.32 | 0.58 | 0.20–0.38 | 0.25–0.41 | 0 / 4 |
| 8 | 0.33 | 0.58 | 0.21–0.28 | 0.25–0.32 | 0 / 4 |
| 16 | 0.34 | 0.57 | 0.19–0.27 | 0.24–0.33 | 0 / 4 |
| 64 | 0.39 | 0.57 | 0.22–0.35 | 0.26–0.39 | 0 / 4 |

- **Verdict: `not shared`.** No cell at any dimension is shared (0 of 4 seeds in all 25 cells).
- The map is far from a symmetry: it is many-to-one (57–58% distinct images, where a symmetry gives 100%).
- It is also far from chance. A random table against context 0 preserves 0.1–0.8% of the facts. The trained
  tables preserve 18–39% at d = 64.
- **The preserved share rises with the number of contexts** at d = 64 and 96. At d = 96 it is 0.05, 0.23, 0.35,
  0.36 and 0.45 at s = 2, 4, 8, 16 and 64. Below d = 64 it is 0.17–0.35 with no steady trend.

## C. A new context

Operators and all trained tables frozen; only the new table of 86 codes is fitted. `bce/all` at d = 64, single-hop
F1 over the new context's 170 rows (seed means), and the level by seed:

| s | 250 | 500 | 1,000 | 2,250 | 4,500 | 9,000 | Level at 2,250 | Level at 9,000 |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.00 | 0.00 | 0.11 | 0.89 | 1.00 | 1.00 | single hops 1 / 4 | single hops 4 / 4 |
| 2 | 0.00 | 0.02 | 0.16 | 0.82 | 1.00 | 1.00 | none | single hops 4 / 4 |
| 4 | 0.00 | 0.03 | 0.18 | 0.82 | 1.00 | 1.00 | none | single hops 4 / 4 |
| 8 | 0.00 | 0.00 | 0.21 | 0.85 | 1.00 | 1.00 | none | single hops 4 / 4 |
| 16 | 0.00 | 0.00 | 0.11 | 0.82 | 1.00 | 1.00 | none | single hops 4 / 4 |
| 64 | 0.00 | 0.00 | 0.07 | 0.59 | 0.99 | 1.00 | none | single hops 4 / 4 |

- **Verdict: `not placed` at 2,250 and `single hops` at 9,000, at every s.** The s = 8 row is the review's ninth
  copy. No seed passes the whole gate at any s, at d = 64 or 96.
- **Single hops are exact; chains are not.** At 9,000 updates and d = 64:

  | s | Held-out 2-hop, new | Held-out 2-hop, trained | Set chains, new | Set chains, trained | Identity, new |
  |---|---|---|---|---|---|
  | 1 | 0.70–0.86 | 1.00 | 0.58–0.69 | 1.00 | 0.12–0.75 |
  | 2 | 0.39–0.76 | 0.96–1.00 | 0.36–0.66 | 1.00 | 0.00–0.12 |
  | 4 | 0.47–0.53 | 0.86–0.95 | 0.44–0.52 | 0.97–0.99 | 0.00–0.12 |
  | 8 | 0.39–0.55 | 0.77–0.83 | 0.34–0.50 | 0.92–0.96 | 0.00–0.25 |
  | 16 | 0.59–0.70 | 0.65–0.77 | 0.53–0.58 | 0.88–0.90 | 0.12–0.81 |
  | 64 | 0.70–0.72 | 0.54–0.79 | 0.69–0.73 | 0.88–0.93 | 0.69–1.00 |

- Between 2,250 and 9,000 updates the new context's held-out 2-hop falls at s = 8 (0.60 to 0.46 on seed means)
  while its single hops become exact. Its codes end at 1.0–1.5 times the trained norm.
- **Dependence on s.** The number of updates to exact single hops does not fall as the operators see more
  contexts. It is slowest at s = 64 (0.59 at 2,250 updates against 0.82–0.89).
- At d = 96 single hops are reached sooner at small s (4 / 4 seeds at 2,250 updates for s = 1 and 2, 2–3 of 4 for
  s = 4 and 8, none for s = 16 and 64). Chains fail in the same way.
- **`base/all`** (membership plus detached mapping) is `not placed` in every cell, as expected: single-hop F1
  0.75–0.84 at 9,000 updates at d = 64 and 0.83–0.90 at d = 96 (seed means). One seed of 48 reaches single hops
  (s = 64, d = 96).
- **Check, not a finding:** the trained state is identical before and after binding in all 48 models.

## D. Untold facts

`bce/converse` (`child` and `near` never told for the new context) and `bce/half` (88 of 170 rows untold), d = 64,
9,000 updates. Ranges over seeds.

| s | `converse`: untold F1 | of which `child` | of which `near` | Snapped | `half`: untold F1 | `half`: rejection | Snapped |
|---|---|---|---|---|---|---|---|
| 1 | 0.28–0.71 | 0.07–0.64 | 0.65–0.92 | 0.14–0.33 | 0.18–0.25 | 0.50–0.75 | 0.04–0.09 |
| 2 | 0.17–0.84 | 0.00–0.89 | 0.46–0.74 | 0.02–0.10 | 0.14–0.27 | 0.38–0.56 | 0.02–0.06 |
| 4 | 0.26–0.75 | 0.00–0.68 | 0.56–0.88 | 0.02–0.23 | 0.15–0.25 | 0.38–0.56 | 0.02–0.05 |
| 8 | 0.40–0.87 | 0.25–0.89 | 0.67–0.83 | 0.00–0.09 | 0.20–0.30 | 0.25–0.69 | 0.01–0.06 |
| 16 | 0.24–0.86 | 0.00–0.98 | 0.67 | 0.00–0.14 | 0.22–0.28 | 0.56–0.81 | 0.01–0.05 |
| 64 | 0.24–0.88 | 0.00–1.00 | 0.67 | 0.03–0.28 | 0.15–0.29 | 0.56–0.88 | 0.00–0.05 |

- **Verdict: `not supplied`** at every s, on the fitted table and on the snapped one. No cell has 3 of 4 seeds at
  0.90; none has one seed at 0.90 over all untold rows. Told rows are exact in both arms.
- **Withheld `child` varies from nothing to exact across seeds.** At s = 64 the four seeds give 0.96, 0.00, 1.00
  and 0.14; at s = 16, 0.98, 0.07, 0.00 and 0.00. At 4,500 updates the same seeds are at 0.00–0.54, so where it
  appears it appears late. In the flat line a withheld `child` was answered at 0.09–0.15 in every seed
  ([new entities v1](set-new-entities-v1-results.md)). No dependence on s can be read from four seeds with this
  spread.
- **Withheld `near`** is at 0.67 in most seeds at s ≥ 8 with rejection not applicable. Which answers make up that
  value was not read.
- **`bce/half`** is low everywhere (0.14–0.30), and rejection of empty untold rows is 0.25–0.88.
- Snapping to trained context 0 makes every read worse, as it must when positions are not shared.
- d = 96 gives the same verdicts (untold F1 0.17–0.99 for `converse`, one seed at 0.99 at s = 2; 0.12–0.38 for
  `half`).

## Post hoc: matched exposure per context

Outside the contract; `experiments/set_split_code_exposure.py`, `reports/set-split-code-exposure-posthoc.json`.
Run because the main run's budget gave a context at s = 8 one eighth of the s = 1 exposure, and most failing cells
were still improving.

- **Design.** `split` at s ∈ {2, 4, 8} and d ∈ {48, 64}, trained for 16,000·s updates on the main run's
  initialisation and query stream, so that each context has the s = 1 exposure. Seeds 460–463. The gate is read
  over all contexts at 16,000, 32,000, 64,000 and 128,000 updates. Nothing else differs from the `split` arm. No
  reading was fixed beforehand.
- **Check.** The state at 16,000 updates equals the main run's saved state bit for bit in all 24 fits, and the
  gate values at 16,000 equal the main run's.

Seed means, single-hop set F1 / held-out 2-hop F1, and seeds passing the whole gate:

| Cell | 16,000 (main run) | 32,000 | 64,000 | 128,000 |
|---|---|---|---|---|
| s = 2, d = 48 | 0.96 / 0.88, 0 | 0.97 / 0.89, 0 | | |
| s = 2, d = 64 | 1.00 / 0.99, 4 | 1.00 / 0.99, 2 | | |
| s = 4, d = 48 | 0.88 / 0.83, 0 | 0.92 / 0.84, 0 | 0.94 / 0.85, 0 | |
| s = 4, d = 64 | 0.99 / 0.90, 0 | 0.99 / 0.92, 0 | 0.99 / 0.93, 0 | |
| s = 8, d = 48 | 0.77 / 0.67, 0 | 0.88 / 0.77, 0 | 0.92 / 0.81, 0 | 0.95 / 0.84, 0 |
| s = 8, d = 64 | 0.96 / 0.80, 0 | 0.98 / 0.86, 0 | 0.99 / 0.86, 0 | 0.98 / 0.87, 0 |

- **No cell that failed at 16,000 updates passes at matched exposure**, on seed means or in any seed. d = 48, the
  one-context d\*, does not pass at s = 2, 4 or 8.
- **More exposure helps, and levels off.** At s = 8, d = 64 the gain comes between 16,000 and 32,000 updates;
  single hops then stay at 0.98–0.99 and held-out 2-hop at 0.86–0.87. At s = 8, d = 48 single hops are still
  rising slowly at 128,000 (0.92 to 0.95 over the last doubling).
- **Chains do not improve with single hops at small s.** Trained-adjacent 4-hop F1 falls from 0.82 to 0.77 at
  s = 4, d = 64 and from 0.95 to 0.85 at s = 2, d = 48 as training is extended. s = 2, d = 64 passes in 4 of 4
  seeds at 16,000 and in 2 of 4 at 32,000 (empty-answer rejection on trained-adjacent 4-hop chains).
- **Positions move together with training, and stay unshared.** At s = 8, d = 64 the nearest-position map
  preserves 0.38–0.47 of the facts at 128,000 updates against 0.30–0.36 at 16,000, and the snapped tables reach
  single-hop set F1 0.41–0.46 against 0.25–0.32.
- **Reading.** The rise of the passing dimension with the number of contexts is not an effect of the budget in
  the range tested. What the dimension is at matched exposure is not known beyond that: d = 96 was not
  rerun, and in the main run it passes at s = 4 and not at s = 8.

## Interpretation

- **[evidence]** Moving the copy factor out of the operator space works as a saving. With decoding inside the
  context and one table per context, eight contexts are read at d = 96 about as well as the flat code reads them
  at d = 256, and 64 contexts read like 8.
- **[evidence]** It does not work as a factorization. The operators do not come to act on one set of 86 positions:
  the tables differ between contexts, a table fitted to a new context does not compose, and withheld rows are not
  supplied. The solution in which every context holds the same table exists at d = 48 for every s **[derived]**
  and is not what training finds.
- **[evidence, post hoc]** The growth of the dimension with s is not the budget: at the s = 1 exposure per
  context, d = 48 fails at s = 2, 4 and 8 and d = 64 fails at s = 4 and 8.
- **[hypothesis]** That growth follows from the unshared tables. With tables that are not shared,
  one bank has to map s different embeddings of the same structure, which is the flat code's load with fewer
  competing candidates. The rise in preserved facts with s is the direction expected if more contexts push the
  tables together, and it stops far short of shared positions.
- **[evidence]** Binding by fitting gives lookup, not placement. Membership loss on the told rows fits each row and
  leaves the chains wrong; the mapping loss with frozen operators does not fit the rows. This is the flat line's
  pair of results ([set operators v1](set-operators-v1-results.md),
  [mapping post hoc](set-new-entities-mapping-posthoc.md)) repeated in the split space.
- **[hypothesis]** A binder that recognizes positions has nothing to recognize here: there is no shared code book
  of positions for it to assign. A stream of generated instances (B2) trained as in this study would inherit that.
- **Not explained:** why a withheld `child` is exact in some seeds and absent in others.

## Limits

- **Fixed budget for s ≤ 8**, so reading A mixes the number of contexts with exposure per context. The post hoc
  run separates them for s ≤ 8 at d = 48 and 64 only, with no reading fixed beforehand. s = 16 and 64 were not
  given the s = 1 exposure.
- **Exact copies, context told, the row told.** As in the contract: a pass would not have shown a schema, and the
  failure to share positions is on a world where sharing was possible by construction.
- **`not shared` is a statement about nearest rows.** Tables that agree up to a linear map commuting with the
  operators would also read as not shared. The snapped-table and new-context reads do not depend on that.
- **Latent chains at threshold 0**, not the deployed executor with re-encoding and calibrated thresholds, which
  repairs chains up to single-hop accuracy in the flat line.
- **Four fresh seeds, one fixture.** Seeds 460–463 were not used before; nothing was selected on them.
- **No comparison with message passing over the told facts**, which is exact on every told read here.
- The d\* grid stops at 96, so the dimension at which s ≥ 8 passes is not known.

## Next step

The user's. Options, not ranked by anything measured:

1. **Give the tables a reason to share positions**, still on copies: tie them (the `told` arm, which is the s = 1
   fit by construction and so only a reference), or re-initialise a context's table at intervals so that the
   operators are trained to be bound to quickly. The second is the regime of the source model (memory reset per
   environment).
2. **Go to generated instances (B2)** with the binding step inside training, on the reading that fixed tables
   fitted beside the operators will not produce positions.
3. **Read the deployed executor** (re-encoding, calibrated thresholds) on the saved `split` states at d = 64 and
   96, to see how much of the gap at s ≥ 8 is the upward hop's threshold. No training.
4. **Message-passing baseline** on the same reads, which the direction review asks for before more is built.

The three choices made at the go-ahead (context told, positions fitted on copies, generated instances deferred)
were mine and remain open.

## Computation

Main run (`reports/set-split-code-v1-runtime.json`):

- 10,312 s wall on 5 workers; summed worker CPU 51,446 s (14.3 hours), against an estimate of about 8 CPU hours
  and 2 hours wall. AMD Ryzen 5 3600, one thread per worker, float32, CPU only.
- **Fits:** 140, totalling 4,800,000 updates (120 `split`, 20 `flat`). Per update with 5 workers sharing the CPU:
  `split` 2.9–4.5, 3.2–5.4, 3.7–7.2, 6.1–10.8 and 9.2–18.9 ms at d = 24, 32, 48, 64 and 96; `flat` 2.9–4.9 ms at
  d = 64, 14–20 ms at s = 8, d = 256 and 39–43 ms at s = 8, d = 384. Training took 37,118 CPU seconds.
- **Binding:** 192 fits of 9,000 updates on 86·d parameters (1,728,000 updates), 5.7–10.3 ms per update including
  the snapshot reads; 13,510 CPU seconds.
- **Evaluation:** 1,768 full reads (583 CPU seconds, with 229 more for the snapped tables). A flat read at s = 8
  took 9–18 s.
- **Trainable parameters:** `split` 4,401 to 565,281; `flat` 27,425 to 854,049.
- Peak RSS 0.46 GB per worker.
- **Storage:** 68 MB of saved states in `runs/` (not tracked). No fit was resumed.
- **One hop at s = 8:** `split` at d = 96 costs d² + 86·d = 17,472 multiply-adds; `flat` at d = 384 costs
  d² + 688·d = 411,648; sparse traversal about 3.
- No selection or tuning.

Post hoc (`reports/set-split-code-exposure-posthoc-runtime.json`): 2,222 s wall on 5 workers, summed worker CPU
10,802 s (3.0 hours). 24 fits totalling 1,792,000 updates, at 3.7–4.5 ms per update at d = 48 and 5.9–7.8 ms at
d = 64; 464 full reads. Peak RSS 0.29 GB per worker; 3.5 MB of saved states. No fit was resumed. No selection.
