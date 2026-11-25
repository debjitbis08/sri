# Memory interface v5: nonlinear rule families (contract)

2026-11-26. Frozen when committed with `experiments/memory_interface_v5.py` (a wrapper over the v4 runner). The user
asked for this step ("do the Step 2 too after this") after I proposed a harder rule world. The families, sizes and
readings are mine; the user was not available to review them before the run.

## Why

In v3 and v4 every map is a signed permutation of the features, z' = S Π z: each output feature is one input feature,
possibly negated. That is linear in the ±1 features, and the heads' gated bilinear forms can represent it with 28
forms over codes that are linear in z **[derived]**. The fixture therefore suits the heads' form class. The program
needs a relational component that learns any relation from examples, with no built-in form. This study keeps
everything from v4 and replaces two thirds of the rules with rules that are not linear in the features.

## Questions

1. Do the heads and the predictor infer untold rows of rules that are not linear in the features?
2. Does one family break one learner and not the other, and does score-sum fusion cover the gap?

## Rule families

Entities are all 2^P sign vectors (P = 10, n = 1,024), as v2. Every map is a bijection of the cube (asserted).

| Family | rule | share of output features linear in a single input feature (P = 10, seed 540, one example) |
|---|---|---|
| `perm` (control) | z'_k = s_k z_π(k) (v3) | 10 of 10 |
| `parity` | z'_k = s_k z_π(k) · z_a(π(k)) for about half the k, else as `perm` (an invertible GF(2) map: I + U with U strictly upper triangular, one extra feature per row with probability 1/2, then permuted and signed) | 4 of 10 (the others are products of two features, uncorrelated with every single feature) |
| `cond` | z'_c = z_c; the other outputs follow signed permutation A if z_c = +1 and B if z_c = −1 | 3 of 10 (the others correlate 0.5 with each of two inputs) |

12 maps: 4 per family. 8 set relations, each the union of two maps of one family (perm, parity, cond, parity, cond,
perm, parity, cond: 2 / 3 / 3). Chains (v3's draws) mix families.

Each rule is fixed by a few rows: about log2(P! · 2^P) bits for `perm`, plus at most P bits for the extra features of
`parity` and log2 P bits plus a second permutation for `cond`, all far below the 819 told rows **[derived]**.

## Prior work

- **Parity learning.** Sparse parities are hard for gradient methods in general; for k-sparse parities SGD needs
  about n^k steps, so k = 2 products of known features are easy (Barak et al. 2022, "Hidden progress") **[familiar]**.
  Each `parity` output here is a product of at most two features.
- **Conditional computation.** `cond` is a two-expert rule gated by one feature: a mixture-of-experts form
  **[familiar]**. An MLP represents it directly; bilinear forms over codes need product features of the source.
- **Representational argument [derived].** Both new families are linear in z_j and quadratic in z_i. A bilinear
  score E_j^T B E_i can represent them if the shared encoder's codes contain the needed pairwise products of source
  features. The encoder (P → 128 → 64, ReLU) can compute them, but it is shared across all relations and both
  roles, and must also keep the linear features. Nothing here is outside what either learner can represent, so this
  tests learning, not capacity.
- **Cheaper alternative.** Single-family worlds (three studies) would separate interference between families from
  difficulty; a mixed world tests both at once at one third of the cost, and the `perm` family is the control.

## Setup

v4 exactly (n = 1,024, f = 0.8: 819 told and 205 untold rows per relation; heads lr 3e-3 with weight decay 0.1 on B
and codes and gain fixed; predictor weight decay 0.1; 48,000 updates each; v3's untold rows, chains and arms), with
the world above. v4's settings are fixed before v4's results are known; this contract runs them whatever v4 finds.
Seeds 540, 541, 542 (fresh). 3 fits.

Reads: v4's (single-hop fits, fusion rules, chains, v3 summary readings) plus every fit and fusion rule per family
on told and untold rows.

## Readings (fixed before the run)

Per family, on untold map exact; "2 of 3" means at least two seeds.

- **`<learner> handles <family>`**: told map exact ≥ 0.99 and untold ≥ 0.90 in 2 of 3.
- **`<learner> reading`**: `learns` if the seed mean untold ≥ 0.50; `memorises` if told ≥ 0.99 and untold ≤ 0.10;
  otherwise `partial`.
- **`sum beats both`** per family: `sum` ≥ max(snap, heads) + 0.02 in 2 of 3.
- v4's whole-world readings (`heads confirm`, `predictor confirm`, `veto costs`, v3's readings) are reported for
  this world too.

**Expected [hypothesis].** Both handle `perm` (as v4). The predictor (an MLP over the source code) handles `cond`
and `parity` better than the heads, whose bilinear readout needs product features from a shared encoder. Fusion helps
most on the nonlinear families. Not predicted: whether the nonlinear families make the `perm` rules worse through
the shared encoder.

## Scaling

As v4: per source a memory read costs O(n · d) after the query; full head scoring O(H · d² + H · n · d). The rule
families change only the data, not any cost.

## Computation

Runtime JSON `reports/memory-interface-v5-runtime.json` (phases per fit). Estimate: 3 fits at once, about 2,300 s
each plus 100–400 s of chain reads, about 45 minutes wall. Selection: none (settings from the stabilisation probe).
