# Memory interface v1: results

Ran 2026-11-25 under the [frozen contract](memory-interface-v1.md) (contract and runner at 468e726). Seeds 524–527,
12 fits, GPU. Reports: `reports/memory-interface-v1.json`, `-summary.json`, `-runtime.json`. The runtime record says
the tree was dirty: the uncommitted files were the v2 wrapper and contract and the depth post hoc script, not the
v1 runner (its hash is in the runtime record).

**Outcome: on told facts every hop is exact at every size, and the snap with the heads as critic matches full
scoring at about 3 head evaluations instead of n. Chains fail only where they cross an untold fact, which neither
component can infer in this world. There the snap is valid and wrong 98–99% of the time, and the critic rejects
those snaps: it turns confident wrong answers into "no answer", but it cannot supply the right one.**

## Readings

| Reading | n = 64 | n = 256 | n = 1,024 |
|---|---|---|---|
| `heads fit`, `predictor fit` (told rows) | yes | yes | yes |
| `<arm> holds` (map d8 ≥ 0.80 and set d3 ≥ 0.80) | no arm | no arm | no arm |
| `snap matches full` | yes | yes | yes |
| `snap-critic matches full` | yes | yes | yes |
| `shortlist-query matches full` | yes | no (sets) | no (sets) |
| `shortlist-source matches full` | no | no | no |
| `critic separates` (false accepts and rejects ≤ 0.05) | **yes** (0.000 / 0.002) | **yes** (0.000 / 0.002) | **yes** (0.002 / 0.003) |
| `critic adds` (map d8 exact +0.05) | no (0.00) | no (0.00) | no (0.00) |

No arm `scales`, because no arm `holds` at any n. The contract expected that (untold hops recur in every chain).

## Hops on told facts are exact

Member-level exact on told rows, over all hops, was 1.00 for `heads-all`, `snap` and `snap-critic` on maps and sets
at every n. On map chains, exact states at depth t were 0.80, 0.64, 0.51, 0.41, 0.32, 0.26, 0.20, 0.16 for every
working arm and every n. That is 0.8^t: the chance that a start's path never crosses one of the 20% untold rows.
So every failure in the chains is a failure to infer an untold fact, not a failure of hop mechanics.

| Single hop (seed means) | heads, told | heads, untold | snap, told | snap, untold |
|---|---|---|---|---|
| maps exact, n = 64 / 256 / 1,024 | 1.00 / 1.00 / 1.00 | 0.00 / 0.00 / 0.00 | 1.00 / 1.00 / 1.00 | 0.00 / 0.00 / 0.00 |
| sets F1, n = 64 / 256 / 1,024 | 1.00 / 1.00 / 1.00 | 0.01 / 0.08 / 0.16 | 1.00 / 1.00 / 1.00 | 0.04 / 0.09 / 0.19 |

Entity codes here are free vectors, one per entity, and a map is a global assignment, so untold rows carry no
inferable information for either component. The study therefore measures the interfaces on memorized knowledge plus
facts that cannot be inferred. [Memory interface v2](memory-interface-v2.md) repeats it where untold facts follow a
rule and codes come from features.

## The two interfaces

| Arm (map chains) | Candidate recall, hop 1 | Head evaluations per state | Exact d8 at n = 1,024 |
|---|---|---|---|
| `heads-all` | — | n (64 / 256 / 1,024) | 0.16 |
| `shortlist-source` (memory by the source's own code) | 0.13 / 0.03 / 0.01 = 8/n | 8 | 0.00 |
| `shortlist-query` (memory by the predictor's query, top 8) | 0.80 | 8 | 0.16 |
| `snap` | — | 0 | 0.16 |
| `snap-critic` | 0.80 | 2.8–2.9 | 0.16 |

- **Memory without a query does not work.** Keys near the source's own code contain the answer at chance rate
  (recall exactly 8/n). Nothing in training places an entity's relational partners near it. Memory has to be
  addressed by a relation-specific query.
- **A fixed shortlist fails on large answer sets.** On set chains `shortlist-query` loses told answers at larger n
  (told member exact 0.91–0.93 at n ≥ 256; set F1 at depth 3: 0.46 at n = 1,024 against 0.73 for `heads-all`). The
  set relations have uneven answer counts (mean 2.5, some sources far more than 8), and a top-8 cap cuts them. The snap
  sizes its candidate list by the read score, so it does not (told exact 1.00).
- **Snap plus critic costs about 3 head evaluations per state** at every n, and matches full scoring on both kinds of
  chain. The memory read itself is n · d multiplications brute force (O(d log n) with approximate search, not run).

## Validity is not correctness

- **On told rows the snap is right** (wrong members 0.05 / 0.08 / 0.14 of all snapped members over chains; these come
  from untold rows reached along the chain).
- **On untold rows 98–99% of snapped members are valid stored entities that are the wrong answer.** The snap always
  produces a valid state, as it must, and that state is almost never the answer.
- **The critic separates them.** Of wrong candidates on untold rows it accepts 0.0–0.6%; of right candidates it rejects
  0.2–0.3%. A wrong snap becomes an empty answer.
- **It does not add correctness.** Map chains are unchanged (gain 0.00 in every seed), because an empty answer is as
  inexact as a wrong one. On set chains precision improves a little (F1 at depth 3: 0.71 → 0.75 at n = 1,024; untold
  member exact 0.49 → 0.61, mostly correct empty answers).

**[read]** The two responsibilities the user separated are separate here: the snap guarantees a valid state, the
critic certifies correctness. Where the facts are known both are exact. Where nothing can know the fact, the critic
reliably says "not this", which is what a critic can do. **[hypothesis]** Its value for depth is then in search: a
rejection is a signal to try another route (backtracking) or ask, not a repaired answer.

## Depth (post hoc, saved states, no training)

- **Random map chains to depth 32** (`experiments/memory_interface_depth_posthoc.py`,
  `reports/memory-interface-v1-depth-posthoc.json`): on starts whose true path used only told rows, every arm was
  exact at depth 8 and 16 at every n, and at depth 32 at n ≥ 256. Such paths are rare at depth 32 (0.1% of starts),
  so this read is thin there. At n = 64 no path survived to depth 32, so its 0.25 there is not an estimate.
- **Told-row walks to depth 64** (`experiments/memory_interface_walk_posthoc.py`,
  `reports/memory-interface-v1-walk-posthoc.json`): each start's next relation is drawn among the maps whose row is
  told for its current true entity, so every hop is a known fact; 512 starts (all at n ≤ 256). **`heads-all`, `snap`
  and `snap-critic` are exact at depth 8, 32 and 64 in every seed at every n** (1.00 everywhere).

**[read]** With a snap after every hop, depth costs nothing on known facts: 64 hops at 1,024 entities with no error.
The depth problem of the earlier studies (latent rollout, coarse level, rollout training) does not arise when each
hop ends at a stored state.

## Critic retry budget (post hoc, saved states, no training)

`experiments/memory_interface_budget_posthoc.py`, `reports/memory-interface-v1-budget-posthoc.json`. Single hops; the
heads judge the snap plus r further keys by read score (r = "all" is the heads over every key). Seed means.

| Untold map rows | r = 0 | r = 2 | r = 8 | r = 32 | all keys |
|---|---|---|---|---|---|
| exact, n = 1,024 | 0.000 | 0.000 | 0.000 | 0.000 | 0.001 |
| empty answer (abstains), n = 1,024 | 0.99 | 0.98 | 0.97 | 0.94 | 0.88 |
| wrong members accepted per row, n = 1,024 | 0.008 | 0.017 | 0.032 | 0.062 | 0.136 |
| head evaluations per row, n = 1,024 | 0.7 | 2.7 | 8.7 | 32.7 | 1,024 |

Told rows are exact at every budget (1.00, no wrong member accepted). On untold rows a larger budget never finds the
answer here. It only gives the critic more wrong candidates to accept, at a rate that grows with n (wrong accepted
per row with all keys: 0.011 at n = 64, 0.037 at 256, 0.136 at 1,024). **[read]** A critic's false-accept rate per
candidate is small, but the number of candidates multiplies it. Search widened without a better proposer adds errors,
not answers. On set rows many sources have no answer at all (abstentions on told set rows 0.25–0.62 are right
answers), so set "exact" on untold rows (0.24–0.60) is mostly correct empty answers.

## Computation

2,941 s wall with 4 GPU workers (GTX 1650); 11,757 worker CPU seconds (heads 6,953, predictor 4,183, reads 621);
updates per fit 3,000 · n/64 for each component; largest worker peak RSS 1.3 GB. Before freezing: probes and smoke
on seed 520 (`reports/memory-interface-v1-probe*-runtime.json`, `-smoke-runtime.json`).
