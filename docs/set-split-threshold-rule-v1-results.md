# Split code threshold rule v1 (results)

2026-11-16. Results of the [frozen contract](set-split-threshold-rule-v1.md) at `e450a91`. Reports:
`reports/set-split-threshold-rule-v1.json`, `-summary.json`, `-runtime.json`; states in
`runs/set-split-threshold-rule-v1/`. Fresh seeds 468–471, pressure v1's `dense` arm, no pressure.

## Headline

| Reading | Verdict | Expected |
|---|---|---|
| `fits` | yes (4 of 4 seeds) | yes |
| `replicates` | **yes**: withheld `child` F1 0.75 (0.59, 0.75, 0.78, 0.87) | yes |
| `answered` | **no**: 0 of 4 seeds at 0.90 | no |
| `no cost on told` | yes, at the bar: F1 0.982 against 0.98, empty rejection 1.00 | some cost |
| `cosine answered` | no: 0.84 (0.69–0.94), 1 of 4 seeds at 0.90 | |

- **The post hoc finding holds on fresh seeds.** With the lowest threshold that keeps the taught contexts exact,
  fixed before the run, a `child` relation never taught in a context is answered there at 0.75, against 0.23
  under pressure v1's tie rule on the same states. The true parent is ranked first in 0.93 of queries
  (0.88–0.96).
- **It is not answered by the 0.90 bar**, with the trained score or with cosine.
- **`near` gets worse under the rule** with the trained score (0.45 against 0.67 for the `step` neighbour alone):
  a lower threshold lets in wrong positions and does not bring in the backward neighbour.

## Reads

Seed means (range). Singleton queries.

| Read | Trained score | Cosine |
|---|---|---|
| Withheld `child` F1, contexts 4–7 | 0.75 (0.59–0.87) | 0.84 (0.69–0.94) |
| Withheld `child`, empty-answer rejection | 0.97 (0.88–1.00) | 1.00 |
| Withheld `near` F1 | 0.45 (0.33–0.55) | 0.62 (0.60–0.68) |
| Told relations on contexts 4–7: F1 | 0.98 (0.98–0.99) | 0.99 (0.99–1.00) |
| Told relations on contexts 4–7: empty rejection | 1.00 | 0.85 (0.78–0.94) |
| All relations on contexts 0–3: F1 | 1.00 | 1.00 |
| All relations on contexts 0–3: empty rejection | 1.00 | 0.87 (0.82–0.93) |
| `child` threshold | −4.25 to −3.75 | 0.40 to 0.45 |

- **The trained score pays a little on the told relations**: F1 0.98 on contexts 4–7 against 1.00 at the trained
  threshold, mostly on `flip` (0.92–0.98) and `parent` (0.96–1.00), with no loss of empty-answer rejection. The
  reading passes at its bar (0.982 against 0.98). Cosine pays in empty-answer rejection on told and taught
  relations alike (0.85–0.87), so its higher withheld F1 is not free.
- **Seed 469 is the weak one** under both decoders (0.59 and 0.69). It also has the lowest ranking (0.88).
- For reference, pressure v1's tie rule on these states: 0.23 (0.14–0.42).

## Interpretation

- **[evidence]** The transfer measured in pressure v1 with no pressure is confirmed on fresh seeds, and most of
  the gap between ranking (0.93) and the earlier answer (0.20–0.23) was the threshold's tie rule.
- **[evidence]** A gap remains after the rule: 0.75 against a ranking of 0.93 and a taught 1.00. The pressure v1
  read put it in the direction of the untaught hop (cosine to the true parent about 0.6 against 0.96).
- **[hypothesis]** What pressure has to supply is therefore narrower than "transfer": making the untaught hop
  point at its answer as firmly as a taught one. That is a property of the operators (`child` as the converse
  of `parent`), which is what more contexts and table resets moved.

## Limits

- One arm, one dimension, exact copies, four seeds, singleton queries. Sets and chains under the rule were not
  read; low thresholds cost precision on large sets in the flat line.
- The rule's grid is coarse (0.25), and the lowest equally good threshold has no margin on the false side by
  construction. Two empty `child` queries per context make that rejection read coarse.
- `replicates` was set from the post hoc range, so it tests agreement with that range and nothing stronger.

## Next step

The user's. The open quantity is the direction of the untaught hop. Two ways to press on it, neither run:
table resets or more contexts with this read (pressure v1 found a small gain), or a training term that asks the
operators themselves to agree with their converses.

## Computation

`reports/set-split-threshold-rule-v1-runtime.json`: 172 s wall on 4 workers, summed worker CPU 675 s. 4 fits,
64,000 updates at 10.3–10.6 ms per update (AMD Ryzen 5 3600, one thread per worker, float32, CPU). Reads under a
second per fit. Peak RSS 0.35 GB per worker; 2.2 MB of saved states. No fit was resumed. No selection or tuning.
