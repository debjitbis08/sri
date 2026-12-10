# Phase K.7 Closure

**Phase K.7 closed after smoke seed `837` passed all six gates on clean commit `b50ed6cfb79b89bba23a4bb0ee9112a30b31b7cf`.** All `21/21` startup unit tests and the static language-independence audit (`0` violations) passed. Confirmation seeds **`838–842` remain unburned**. [Smoke results and source lock](phase-k7-smoke-results.md)

## Verified Results (`832–837`)

| Seed | `G-K7-1a` | `G-K7-1b` | `G-K7-1c` | `G-K7-2` | `G-K7-3a` | `G-K7-3b` | `T1_feedback_curriculum` | L2 Exp. Err |
|---|---|---|---|---|---|---|---:|---:|
| `832` (gate) | Pass | Pass | Pass | Pass | Pass | Pass | `39` / `1.000` | `0` |
| `833` (dev) | Pass | Pass | Pass | Pass | Pass | Pass | `39` / `1.000` | `0` |
| `834` (dev) | Pass | Pass | Pass | Pass | Pass | Pass | `39` / `1.000` | `0` |
| `835` (dev) | Pass | Pass | Pass | Pass | Pass | Pass | `39` / `1.000` | `0` |
| `836` (dev) | Pass | Pass | Pass | Pass | Pass | Pass | `39` / `1.000` | `0` |
| `837` (smoke) | Pass | Pass | Pass | Pass | Pass | Pass | `39` / `1.000` | `0` |
| **Pooled** | **6/6** | **6/6** | **6/6** | **6/6** | **6/6** | **6/6** | **`234` / `1.000`** | **`0`** |

## Scope & Honest Boundaries
- **What K.7 established:** Role-factorized lexical sharing across clause positions (`1.000` cross-context vs. `0.000` for `ordered_template_factored_l1`), frozen K.6 counter reuse (`max |Δθ_cnt| = 0.0`), scope-local negation and L1$\times$L2 numeral recombination from structured outcome summaries, pure grammar-order flipping with frozen lexicon (`max |Δθ_lex| = 0.0`), 2-shot counterbalanced fast-mapping (`0/96 -> 96/96` pooled across `24` folds with `1.000` retention), and pure feedback-only L1 learning via the combined package of simple-to-complex curriculum, bounded retries, and model-ranked proposals (`39` attempts/seed).
- **What K.7 did NOT claim:** L1's 4-direction comparator matched EM on accuracy (so L1 supports shared lexical bindings rather than an EM accuracy win); L2 used a newly fitted ridge visual classifier on K.5-style features rather than a loaded K.5 checkpoint; and sentence frames/operator slots remain bounded rather than open-ended recursive syntax induction.

Cumulative ledger compute across all `19` K.7 runs: `83.278 s` wall, `79.889 s` CPU, `317,760 KiB` peak child RSS ([cost-ledger.jsonl](../runs/phase_k7/cost-ledger.jsonl)). Phase K.7 stops here for human review.
