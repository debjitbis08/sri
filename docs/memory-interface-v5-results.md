# Memory interface v5: results

Ran 2026-11-26 under the [frozen contract](memory-interface-v5.md) (6fbebad). Seeds 540–542, n = 1,024, 819 told
rows per relation, 3 fits. Reports: `reports/memory-interface-v5.json`, `-summary.json`, `-runtime.json`.

**Outcome: both learners infer untold rows of the nonlinear rules, and the heads stay ahead, contrary to my
expectation. Heads untold map exact: perm 1.000, parity 1.000, cond 0.959 (`heads handles` every family). Snap:
0.91 / 0.86 / 0.85 (`predictor handles` perm only; it `learns` the others, below the 0.90 bar). Feature-conditioned
rules are the hardest family for the heads, and products of two features cost them nothing. With the snap weaker, the
critic now adds to chains: snap-critic depth-8 map chains 0.983 against snap 0.81 (`critic_adds` yes, +0.16 to +0.18
in every seed).**

## Untold map exact per family (seed means; per seed in the summary)

| family | heads | snap | `veto` | `fallback` | `sum` | `either` (oracle) | heads set F1 | snap set F1 |
|---|---|---|---|---|---|---|---|---|
| `perm` (control) | **1.000** | 0.910 | 0.997 | 1.000 | 0.999 | 1.000 | 0.97 | 0.93 |
| `parity` | **1.000** | 0.864 | 0.982 | 1.000 | 0.995 | 1.000 | 0.90 | 0.84 |
| `cond` | 0.959 (0.97, 0.97, 0.94) | 0.848 | 0.973 | **0.988** | 0.970 | 0.985 | 0.88 | 0.83 |
| whole world | 0.986 | 0.874 | 0.984 | **0.996** | 0.988 | 0.995 | | |

Told map exact is 1.00 for both learners in every family and seed. v4 (only signed permutations, seeds 537–539):
heads 1.000, snap 0.979.

## Readings

- **`heads handles`: perm, parity, cond (all).** The heads' gated bilinear forms over a shared encoder infer both
  nonlinear families. Parity rules are as easy as permutations (1.000 on every seed). Conditional rules lose 0.03–0.07
  of untold rows, and the heads' set F1 drops on both nonlinear families (0.88–0.90 against 0.97 on perm).
- **`predictor handles`: perm only.** The snap `learns` parity and cond (0.86, 0.85), below the 0.90 bar. My
  expectation that the MLP predictor would do better than the heads on nonlinear rules is wrong here **[read]**.
- **The mixed world also costs the predictor on perm.** Its perm untold accuracy is 0.91 here against 0.979 in v4,
  where every rule was a permutation. The heads are unaffected (1.000 in both). One reading is interference through
  the shared predictor or the codes **[hypothesis]**; v4 and v5 use different seeds, and the comparison is across
  studies.
- **Critic and chains.** `critic_separates` yes (false accepts 0.1%, false rejects 0.0); the snap is valid but wrong
  on 12% of untold rows, and the critic removes those. Depth-8 map chains: heads-all 0.980, shortlist-query 0.980,
  snap-critic 0.983 at about 3 head evaluations per row, snap 0.81. Set chains to depth 3 (F1): 0.94 / 0.95 / 0.96 /
  0.90. `critic_adds` yes, the first time since v3's n = 64.
- **Fusion.** `sum beats both` no in every family. `fallback` (the veto, and the heads among the read's top 8 when
  the veto leaves nothing) is the best rule on the whole world (0.996 against heads 0.986) and on cond (0.988 against
  0.959, ahead in all three seeds by 0.02–0.05), above the `either` oracle. This was not a fixed reading; it is
  reported as observed.

## What this changes

On this fixture the heads are not limited to rules that are linear in the features: products of two features and
feature-gated permutations are learned from examples with no change to the heads. Both nonlinear families are still
quadratic in the source's features, so this does not show learning of arbitrary relations. Higher-order parities,
rules gated by several features, or rules over richer inputs than sign vectors are the next steps up. The 51-row
memorisation found in v4 was not tested here.

## Caveats

Three seeds, one n, one told fraction. Families are mixed in one world, so interference and difficulty are not
separated (the contract chose this for cost). The settings were selected on a permutation-only world; whether the
predictor would do better with its own tuning on this world is untested.

## Computation

3 fits at once on one GTX 1650: 1,961 s wall; 5,873 worker CPU seconds (heads 3,681, predictor 2,005, reads 186).
Per fit 1,227 s heads, 669 s predictor, 62 s reads with chains. Selection: none.
