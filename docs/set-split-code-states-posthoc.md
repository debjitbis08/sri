# Split code v1: reads of the saved states (post hoc)

2026-11-15. Three reads of the states saved by [split code v1](set-split-code-v1-results.md), run at the user's
go-ahead. Outside the frozen contract; no reading was fixed beforehand, and no threshold of success was set. No
gradient training. Runner `experiments/set_split_code_states_posthoc.py`; report
`reports/set-split-code-states-posthoc.json.gz` and `-runtime.json`.

Seeds 460–463, the 120 `split` states (s ∈ {1, 2, 4, 8, 16, 64} contexts, d ∈ {24, 32, 48, 64, 96}). Reads 1 and 3
use d = 64 and 96, where the new-context tables were saved. "Range" is over the four seeds; other values are seed
means.

## Headline

- **A withheld `child` is ranked right and scored wrong.** On a new context bound with `child` never told, the
  true parent is the top-scoring entity for every query in all 8 states at 64 contexts (0 of 8 states at one
  context). Its score falls on either side of the fixed threshold, which is why F1 ran from 0.00 to 1.00 across
  seeds. One threshold per state gives F1 0.94–1.00 at 64 contexts.
- **The operators come to carry the converse as contexts are added.** On the new table, the agreement between
  `child`'s scores and the transpose of `parent`'s rises from 0.47 to 0.86 (d = 64) and from 0.49 to 0.93 (d = 96)
  between 1 and 64 contexts.
- **A withheld `near` answers the `step` neighbour only**, in every query of every seed at s ≥ 16. The backward
  neighbour is never supplied.
- **The tables are not one arrangement, and do not become one with more contexts.** An operator refitted from one
  context's table reads another context at single-hop F1 0.01–0.21. One table spans about 40 directions at
  d = 96; the stacked tables span 59 at 2 contexts and 85 at 64. Agreement between tables' Gram matrices stays at
  0.45–0.46 from 2 to 64 contexts at d = 64.
- **Under the deployed executor the new context composes.** With re-encoding between hops, chains on the new
  table are at 1.00 for every s at both dimensions, where latent chains were at 0.37–0.78. In the one state
  checked, the latent chain ranks the right answers first and scores them below the threshold.
- **Much of the gap at s ≥ 8 is the threshold and the latent chain.** With calibrated thresholds and re-encoding,
  trained contexts at d = 96 read 0.99–1.00 on single hops and 0.99 on 2- to 4-hop chains at every s. d = 64
  stays short (0.95–0.98 and 0.92–0.97 at s ≥ 8).

## Checks before the reads

- Every checkpoint's sha256 equals the one in the main report (120 of 120).
- Recomputed and equal to the stored values: context 0's singleton hop F1 for each of the seven relations (120
  states), and the withheld-row F1 for `child` and `near` on the bound table (48 states).
- A second run of the script gives an identical report.

## 1. The withheld converse

The table bound with `child` and `near` never told (`bce/converse`, 9,000 updates, operators frozen). 28 `child`
queries with an answer, scored over the context's 86 entities.

| d | s | True parent ranked first | Mean true score | Mean highest false score | F1 at the trained threshold | F1 at the best single threshold | Converse agreement, new table | Converse agreement, trained tables | `near`: `step` neighbour only |
|---|---|---|---|---|---|---|---|---|---|
| 64 | 1 | 0.43–0.71 | −1.0 | −1.6 | 0.07–0.64 | 0.38–0.68 | 0.47 | 0.98 | 0.41 |
| 64 | 2 | 0.18–1.00 | −3.4 | −4.0 | 0.00–0.89 | 0.19–0.93 | 0.46 | 0.94 | 0.77 |
| 64 | 4 | 0.29–1.00 | −1.9 | −3.7 | 0.00–0.68 | 0.35–0.96 | 0.57 | 0.92 | 0.59 |
| 64 | 8 | 0.82–1.00 | 0.1 | −3.1 | 0.25–0.89 | 0.74–1.00 | 0.64 | 0.91 | 0.88 |
| 64 | 16 | 0.86–1.00 | −1.5 | −4.1 | 0.00–0.98 | 0.67–0.98 | 0.69 | 0.91 | 1.00 |
| 64 | 64 | 1.00 | −0.3 | −8.0 | 0.00–1.00 | 0.94–1.00 | 0.86 | 0.94 | 1.00 |
| 96 | 1 | 0.46–0.96 | −2.3 | −3.6 | 0.04–0.50 | 0.38–0.91 | 0.49 | 0.99 | 0.25 |
| 96 | 2 | 0.86–1.00 | 1.1 | −3.3 | 0.43–1.00 | 0.78–1.00 | 0.65 | 0.99 | 0.36 |
| 96 | 4 | 0.57–0.96 | −3.7 | −5.1 | 0.00–0.04 | 0.41–0.98 | 0.59 | 0.94 | 0.75 |
| 96 | 8 | 0.71–1.00 | −0.6 | −4.4 | 0.00–0.82 | 0.68–1.00 | 0.72 | 0.94 | 0.95 |
| 96 | 16 | 0.86–1.00 | −3.3 | −7.0 | 0.00–0.46 | 0.71–1.00 | 0.74 | 0.93 | 0.97 |
| 96 | 64 | 1.00 | −1.4 | −13.3 | 0.00–0.61 | 1.00 | 0.93 | 0.96 | 1.00 |

"Converse agreement" is the correlation, over pairs of people, between the score of j as an answer to `child` of i
and the score of i as an answer to `parent` of j. It is 1 when the `child` operator acts as the transpose of the
`parent` operator on that table. The best single threshold is chosen on the evaluated queries, so that column is
a diagnostic and not a readout.

- **Ranking.** States with the true parent first for all 28 queries: 0, 1, 1, 2, 1, 4 of 4 at d = 64 and
  0, 1, 0, 3, 2, 4 of 4 at d = 96, for s = 1, 2, 4, 8, 16, 64. The rise is not monotone at small s.
- **Scale.** Across the 48 states, F1 at the trained threshold follows the mean true score (rank correlation 0.97)
  and the fraction of true parents above the threshold (1.00). It follows the ranking weakly (0.55). False
  positives are at most 0.07 per query everywhere but s = 1, d = 64.
- **The seed spread in the results document is the threshold.** At s = 64, d = 64 the four seeds have F1 0.96,
  0.00, 1.00 and 0.14 with mean true scores 1.45, −3.27, 1.92 and −1.46, and the highest false score at −7.1 to
  −9.0 in each.
- **The operators move towards the converse.** The distance of the `child` operator from the transpose of
  `parent`, as a fraction of the operator's norm, falls from 1.10 to 0.69 (d = 64) and from 1.03 to 0.58
  (d = 96) between 1 and 64 contexts. Restricted to the span of the new table's people codes it falls from 0.94 to
  0.57 and from 0.87 to 0.47. It is far from zero at every s.
- **The same failure appears on the trained contexts.** There the true parent is ranked first in every state, and
  the fraction above the threshold is 0.12–0.78 at s = 16, d = 64.
- **Transpose read, a check.** Reading `child` as the transpose of the told `parent` scores is exact within
  people in all 48 states, as it must be when the told rows are exact. Without the type restriction it is exact
  at s = 64 and 0.32–1.00 below.
- **`near`.** At s ≥ 16 every `near` query on the new table returns the forward (`step`) neighbour alone, which is
  the F1 of 0.67 in the results document. The backward neighbour alone is returned in at most 0.19 of queries, at
  s = 1 only. `near` is the union of `step` and its converse, and no trained relation is `step`'s converse.

## 2. The tables

Pairs of contexts under the known row correspondence (entity i of one context holds the facts of entity i of the
other). The control permutes the second table's rows within each class. "Refit" is a closed-form least-squares
operator per relation, sending the codes of the relation's domain to the codes of their answer sets, fitted on
the first k contexts and read on the last 4 contexts (single-hop F1 on singletons at the trained threshold).

| d | s | Participation ratio, one table | Stacked tables | Gram agreement (control) | Map residual (control) | Refit k = 1 | k = 2 | k = 4 | k = 8 | k = 16 | Trained operators |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 48 | 2 | 38 | 43 | 0.38 (0.09) | 0.60 (0.70) | 0.12 | | | | | 0.95 |
| 48 | 8 | 30 | 44 | 0.47 (0.13) | 0.56 (0.70) | 0.11 | 0.44 | 0.65 | | | 0.68 |
| 48 | 64 | 28 | 46 | 0.45 (0.11) | 0.51 (0.67) | 0.18 | 0.35 | 0.58 | 0.67 | 0.66 | 0.54 |
| 64 | 2 | 43 | 52 | 0.46 (0.11) | 0.47 (0.60) | 0.07 | | | | | 1.00 |
| 64 | 4 | 41 | 56 | 0.45 (0.09) | 0.48 (0.62) | 0.13 | 0.54 | | | | 0.99 |
| 64 | 8 | 37 | 57 | 0.45 (0.11) | 0.52 (0.66) | 0.07 | 0.44 | 0.59 | | | 0.94 |
| 64 | 16 | 34 | 58 | 0.45 (0.13) | 0.51 (0.66) | 0.12 | 0.46 | 0.53 | 0.96 | | 0.86 |
| 64 | 64 | 34 | 60 | 0.46 (0.13) | 0.44 (0.61) | 0.21 | 0.51 | 0.53 | 0.89 | 0.97 | 0.88 |
| 96 | 2 | 43 | 59 | 0.79 (0.22) | 0.28 (0.55) | 0.01 | | | | | 1.00 |
| 96 | 4 | 46 | 77 | 0.55 (0.11) | 0.35 (0.54) | 0.03 | 0.22 | | | | 1.00 |
| 96 | 8 | 44 | 82 | 0.49 (0.11) | 0.38 (0.57) | 0.02 | 0.39 | 0.85 | | | 0.99 |
| 96 | 16 | 42 | 84 | 0.47 (0.12) | 0.38 (0.55) | 0.04 | 0.47 | 0.84 | 0.99 | | 0.98 |
| 96 | 64 | 40 | 85 | 0.49 (0.12) | 0.32 (0.52) | 0.15 | 0.58 | 0.80 | 0.99 | 1.00 | 0.98 |

Columns: the participation ratio is the effective number of directions a set of codes spans. Gram agreement is
the correlation of the two tables' inner products over pairs of entities, and is 1 for tables equal up to a
rotation. The map residual is the unexplained fraction when one linear map must carry a table and its seven
operator images onto the other context's; it is 0 for tables equal up to a linear map that commutes with the
operators. d = 24 and 32 are in the report and show the same pattern.

- **Different contexts use different directions.** One table spans 34–46 effective directions at d = 64 and 96.
  The stacked tables span 52–60 of 64 and 59–85 of 96, close to the whole space from 4 contexts on.
- **An operator fitted to one table says almost nothing about another** (0.01–0.21), though it reads its own
  table at 0.98–1.00 for d ≥ 64. With 8 contexts' tables it reads the others as well as the trained operators
  do, which is when the fitted tables together span the space.
- **Half-shared geometry, flat in s.** Gram agreement is 0.45–0.46 at d = 64 and 0.38–0.47 at d = 48 for s from 2
  to 64, against 0.09–0.13 for the control. It is higher only at d = 96 with 2 and 4 contexts (0.79, 0.55).
- **Not equal up to a linear map.** The map residual is 0.28–0.60 against 0.52–0.70 for the control. This removes
  the caveat in the results document that "not shared" was a statement about nearest rows only.
- **One table uses slightly fewer directions as contexts are added** (43 to 34 at d = 64, 46 to 40 at d = 96).

## 3. The deployed executor

Thresholds per relation from 6,400 calibration queries per table (training distribution, evaluation sets
removed), pooled over a state's evaluated tables. Re-encoding decodes to a boolean set after each hop and encodes
it again. Non-empty F1; `likes` chains left out.

Trained contexts (up to 8 per state):

| d | s | Single hop, trained threshold | calibrated | `child`, trained threshold | calibrated | 2–4 hops, latent | re-encoded | re-encoded, calibrated | `child/child`, re-encoded, calibrated | Held-out 2-hop sets, re-encoded, calibrated | 3-hop sets of 9–16: F1 / empty rejection |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 64 | 1 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 |
| 64 | 2 | 1.00 | 1.00 | 1.00 | 1.00 | 0.97 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 / 1.00 |
| 64 | 4 | 0.98 | 1.00 | 0.92 | 0.98 | 0.88 | 0.97 | 0.99 | 0.95 | 0.99 | 0.98 / 0.97 |
| 64 | 8 | 0.91 | 0.98 | 0.59 | 0.91 | 0.73 | 0.89 | 0.97 | 0.82 | 0.97 | 0.94 / 0.85 |
| 64 | 16 | 0.82 | 0.96 | 0.42 | 0.85 | 0.61 | 0.68 | 0.92 | 0.72 | 0.94 | 0.89 / 0.57 |
| 64 | 64 | 0.87 | 0.95 | 0.62 | 0.83 | 0.61 | 0.76 | 0.92 | 0.77 | 0.95 | 0.85 / 0.40 |
| 96 | 1 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 |
| 96 | 2 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 |
| 96 | 4 | 1.00 | 1.00 | 1.00 | 1.00 | 0.95 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 |
| 96 | 8 | 0.99 | 0.99 | 0.94 | 0.97 | 0.89 | 0.98 | 0.99 | 0.92 | 1.00 | 0.99 / 0.99 |
| 96 | 16 | 0.97 | 0.99 | 0.84 | 0.96 | 0.83 | 0.96 | 0.99 | 0.90 | 0.99 | 0.96 / 0.88 |
| 96 | 64 | 0.97 | 1.00 | 0.88 | 0.98 | 0.79 | 0.97 | 0.99 | 0.98 | 0.99 | 0.90 / 0.71 |

Single hops and 2–4 hops are singleton queries; "2–4 hops" is the mean of the three lengths.

- **d = 96 at s ≥ 8.** Singleton single hops go from 0.97–0.99 to 0.99–1.00 with calibration, and 2- to 4-hop
  chains from 0.79–0.89 (latent) to 0.99 (re-encoded, calibrated). The calibrated `child` threshold is −0.5 to
  −1.5 in most states at s ≥ 16.
- **d = 64 at s ≥ 8** stays short on single hops (0.95–0.98), so chains stay at 0.92–0.97.
- **Large sets pay for the lower thresholds.** On 3-hop chains from sets of 9–16, empty-answer rejection falls to
  0.71 at d = 96 and 0.40 at d = 64 with 64 contexts. This is the trade between singletons and large sets recorded
  in the flat line.
- The contract's gate was not recomputed under the executor, so no d\* is read from this table.

The new context's table, all rows told (`bce/all`, 9,000 updates), at the trained threshold:

| d | s | Single hop | 2–4 hops, latent | re-encoded | Held-out 2-hop sets, latent | re-encoded | 3-hop sets of 9–16, re-encoded |
|---|---|---|---|---|---|---|---|
| 64 | 1 | 1.00 | 0.68 | 1.00 | 0.65 | 1.00 | 1.00 |
| 64 | 8 | 1.00 | 0.37 | 1.00 | 0.41 | 1.00 | 0.98 |
| 64 | 64 | 1.00 | 0.52 | 1.00 | 0.71 | 1.00 | 0.99 |
| 96 | 1 | 1.00 | 0.77 | 1.00 | 0.76 | 1.00 | 0.99 |
| 96 | 8 | 1.00 | 0.45 | 1.00 | 0.49 | 1.00 | 0.98 |
| 96 | 64 | 1.00 | 0.49 | 1.00 | 0.74 | 1.00 | 0.98 |

- **Re-encoded chains on the new table are exact** (at least 0.999 in every state for singleton chains of every
  length; s = 2, 4 and 16 are in the report and agree). Calibration changes nothing here.
- **The latent chain fails by scale, not by order.** Checked on one state (s = 64, d = 96, seed 460):
  for `parent/parent` on the new table the four true grandchildren are the four top-scoring entities in every
  query, at a mean score of −4.7 against 3.0 on a trained table, and nothing is predicted.
- **The new table reads better than the trained ones.** Its single hops are exact at every s at d = 64, where the
  trained contexts are at 0.82–0.91 at s ≥ 8. It was fitted alone for 9,000 updates with membership loss; a
  trained context had 2,000 updates of the base loss at s ≥ 8.

## Interpretation

- **[evidence]** Reading D of the results document ("not supplied") measured a threshold. The untold converse is
  ranked first on a new context when the operators have seen 64 contexts, and partly at 8 and 16.
- **[evidence]** Reading C ("single hops") was a statement about latent chains. Under the executor the line
  adopted on 2026-11-09, a context bound with frozen operators composes.
- **[evidence]** The operators learn something common across contexts as the contexts multiply: the converse
  carries to a new table. The tables do not: their agreement does not rise with the number of contexts.
- **[evidence]** The hypothesis in the results document, that unshared tables keep the load on the bank, agrees
  with the reads: contexts occupy different directions, the stack fills the space, and an operator is pinned down
  only by several tables together. The reads do not show that this is why the passing dimension rises.
- **[hypothesis]** Two things were both called "the common relations". Rules between relations live in the
  operators and are pushed by the number of contexts. Common positions live in the tables and nothing in the
  training pushes them.
- **[hypothesis]** The score scale on a new table (true answers ranked first, scored low) is the same quantity
  that bound the upward hop and multi-step fold-in in the flat line: gain times squared code norm against a
  fixed bias.
- **Not explained:** why the ranking is not monotone in s at small s (d = 96: s = 2 above s = 4), and why `near`
  never supplies the backward neighbour when `child` is ranked from `parent`.

## Limits

- **Post hoc, four seeds, one fixture.** Nothing was fixed beforehand. The seeds are those of the main run.
- **Ranking is a weaker claim than an answer.** 28 queries per state, each with one true answer among 86
  candidates. The best-threshold F1 uses the evaluated answers.
- **The row correspondence in read 2 is one of many.** The structure has symmetries, and tables that agree under
  another automorphism would read as disagreeing here. The refit transfer does not depend on a correspondence
  between contexts and gives the same answer.
- **The refit uses the mapping targets only**, with a minimum-norm solution where the system is underdetermined
  (k = 1 at d = 96).
- **Thresholds are calibrated per state on the evaluated tables' own training-distribution queries.** For the
  new table they are calibrated on that table.
- **The executor was not read below d = 64**, and the contract's gate was not recomputed, so the dependence of
  the passing dimension on s under the executor is not known.
- **Exact copies, context told, row told**, as in the main run.

## Reproduce and computation

```bash
EV_WORKERS=5 .venv/bin/python -m experiments.set_split_code_states_posthoc
```

- **Cost per state.** Read 1: O(d³ + n₁d²). Read 2: O(s·n₁·d²) for the stacked spectrum, O(R·n₁·d²) per pair and
  per refit. Read 3: per table, 6,400 calibration queries and two passes over the chain types, each
  O(n₁·(n₁·d + d²)) per hop. n₁ = 86, R = 7.
- **Measured** (`reports/set-split-code-states-posthoc-runtime.json`): 29 s wall on 5 workers; summed worker CPU
  138 s. By phase, summed over states: executor 128 s, tables 5.8 s, converse 2.3 s, reproduction 1.3 s, loading
  and hashing 0.9 s. AMD Ryzen 5 3600, one thread per worker, CPU only.
- **States read:** 120, of which 48 for reads 1 and 3. No fits and no optimizer updates. Least squares in closed
  form in read 2 (float64).
- **Peak RSS:** 0.36 GB in the largest worker.
- **Storage:** report 71 KB compressed. No new states.
- No selection or tuning.
