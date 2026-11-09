# Set operator coverage repair v1: results

Run 2026-11-09 under the [frozen contract](set-operators-coverage-v1.md) (SHA-256 prefix `909cd3a97d3ff6b7`),
revision `6e3062c`, clean tree. All 8 new fits completed well inside the 45-minute cap, and no fit was skipped.
The original-sampling cells reuse scaling v1's fits. Final checkpoints, no tuning. Reports:
`reports/set-operators-coverage-v1{.json.gz,-summary.json,-runtime.json}`.

## What happened

**Singleton input coverage repairs grown2 at d = 128 under both losses, in all 4 seeds. Coverage alone is
enough; the fixed-share loss is not needed for the repair.**

- **The intervention happened as specified.**
  - Replaying the original batch stream reproduces the recorded positive-target counts exactly, in all 8 reused
    fits.
  - Under the original sampling, the 2 tree roots appear as an input 0 times, for every relation and set size.
    Every other entity appears.
  - Under `cover`, each root has 201–222 singleton appearances per people-domain relation. The validity floor is
    100.
  - The reused checkpoints match their recorded hashes.
- **The gate.** Under the original sampling it passes in 1 of 4 seeds with the standard loss and 0 of 4 with the
  fixed share. The failing checks are empty rejection on novel length-3/4 chains and held-out 2-hop. Under
  `cover` it passes in **4 of 4 seeds** under both losses. No seed is still improving.
- **The uncovered roots.**
  - Their empty-answer failure drops from 0.53 to 0.009 (std) and from 0.47 to 0.013 (share).
  - Their F1 on chains with an answer rises from 0.03 to 1.00 (std) and from 0.01 to 0.99 (share).
- **The window-root level is repaired as well**, against the prediction. Its empty-answer failure falls from 0.28
  to 0 (std) and from 0.26 to 0 (share), and its non-empty F1 rises from 0.67 to 1.00. Those people already
  appeared as inputs. Their chains run upward through the roots, whose hops are now trained. That route is
  **[hypothesis]**: it was not measured separately.
- **Covered entities do not get worse.** Their empty-answer failure falls from 0.012 to 0 and from 0.008 to 0, and
  their non-empty F1 rises from 0.91 to 0.93 (std) and from 0.94 to 0.97 (share).

Verdicts: std **repaired**, share **repaired**. Under the contract's reading this is "coverage alone suffices".
That statement is scoped to this repair at this point (grown2, d = 128). Scaling v1's evidence that the
fixed-share loss lowers the threshold in the copies family is unaffected.

## Gate (seed means; passing seeds)

| Check (threshold) | orig / std | orig / share | **cover / std** | **cover / share** |
|---|---|---|---|---|
| Single-hop set F1 (0.95) | 1.00 | 1.00 | 1.00 | 1.00 |
| Edge F1 (0.95) | 0.99 | 0.99 | 1.00 | 1.00 |
| Held-out 2-hop F1 (0.90) | 0.95 | 0.99 | 0.96 | 1.00 |
| Held-out 2-hop empty rejection (0.95) | **0.93** | **0.94** | 1.00 | 1.00 |
| L3 novel F1 / empty rejection | 0.96 / **0.94** | 0.97 / **0.94** | 0.98 / 1.00 | 0.98 / 1.00 |
| L4 novel F1 / empty rejection | 0.97 / **0.90** | 0.98 / **0.92** | 0.99 / 1.00 | 1.00 / 1.00 |
| L4 trained-adjacent F1 (0.80) | 0.83 | 0.82 | 0.99 | 0.99 |
| Set chains 2–8 F1 (0.90) | 0.98 | 0.99 | 1.00 | 1.00 |
| Order / identity | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| **Gate: seed mean; passing seeds** | fail; 1 | fail; 0 | **pass; 4** | **pass; 4** |

Per seed, every original-sampling fit that fails does so on empty rejection: length-4 novel in all 7 failing fits,
plus held-out 2-hop and length-3 novel in some. No `cover` fit fails any check.

## Coverage reads (people-domain structured singleton chains, pooled over 4 seeds)

Empty-answer failure is the fraction of starts with an empty true answer where any member scores above 0. F1 is
over starts with a non-empty answer.

| Start group | Empty-answer failure: orig / std | orig / share | cover / std | cover / share | Non-empty F1: orig / std | orig / share | cover / std | cover / share |
|---|---|---|---|---|---|---|---|---|
| Uncovered (2 roots) | 0.53 (170/320) | 0.47 (150/320) | **0.009** (3/320) | **0.013** (4/320) | 0.03 | 0.01 | **1.00** | **0.99** |
| Window root | 0.28 (140/496) | 0.26 (129/496) | **0** | **0** | 0.67 | 0.67 | **1.00** | **1.00** |
| Other | 0.012 (89/7232) | 0.008 (60/7232) | 0 | 0 | 0.91 | 0.94 | 0.93 | 0.97 |

Per seed, the uncovered empty-answer failure is:

- original sampling: 0.36–0.68 (std) and 0.36–0.60 (share);
- `cover`: 0–0.025 (std) and 0–0.037 (share).

The repair holds in every seed.

## Predictions against outcomes

| Prediction | Outcome |
|---|---|
| [derived] orig gives the roots 0 input appearances; cover about 229 per relation | Held: 0, and 201–222 |
| cover lowers uncovered empty-answer failure under both losses | Held: 0.53 → 0.009, 0.47 → 0.013 |
| The window-root group improves less | Failed: it went to 0 under both losses |
| Gate outcome open | Passes in 4 of 4 seeds under both losses |

## Computation

Measured; nondeterministic.

- **Wall time:** 262 s for the whole run on 4 single-threaded workers, against the 45-minute cap.
  - The 8 fits took 80–90 s each, at 5.0–5.6 ms per update including gate probes.
  - Coverage reads on 16 checkpoints plus 8 replays of the original stream took 84 s of wall time.
- **Peak memory:** largest peak RSS 349 MiB.
- **Cost of the change:** none per update; it draws one index from a larger pool.
- **Tuning:** none.

## Limits

- This is one point: grown2, d = 128, 16,000 updates. The repair is not tested at grown4 or grown8. There the
  uncovered sets are larger (6 and 14 people), and singleton coverage per person falls as 1/|class|, to about 56
  per relation at grown8 at 16,000 updates.
- Scaling v1's grown-family brackets were measured with the gap in place. They remain upper bounds for this
  recipe.
- The window-root repair is observed but its route through the roots is not measured.
- The experiment does not address the scaling law, the d = 32 long-chain collapse at n = 86, or mixed-set
  generalization.

## Next step

The user's decision. Possible follow-ups:

- rerun the grown family's brackets (s = 2, 4, 8) with `cover`, to get a gap-free grown growth interval;
- apply `cover` throughout as the default sampler.
