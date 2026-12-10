# Phase K.7 Development Validation Results (`832` Gate + `833–836` Dev)

Completed 2026-12-10. Scope covers all Phase K.7 gates (`G-K7-1a/b/c`, `G-K7-2`, `G-K7-3a`, `G-K7-3b`) plus `T1_feedback_curriculum` across gate seed `832` and all four development seeds `833–836` (`5/5` seeds).

**Smoke seed `837` and confirmation seeds `838–842` remain unburned**, awaiting human review on a clean git commit.

- **Execution ledger:** [cost-ledger.jsonl](../runs/phase_k7/cost-ledger.jsonl)
- **Dev receipts:** [dev-833.json](../runs/phase_k7/dev-833.json) · [dev-834.json](../runs/phase_k7/dev-834.json) · [dev-835.json](../runs/phase_k7/dev-835.json) · [dev-836.json](../runs/phase_k7/dev-836.json)
- **Runtime receipts:** [dev-833-runtime.json](../runs/phase_k7/dev-833-runtime.json) · [dev-834-runtime.json](../runs/phase_k7/dev-834-runtime.json) · [dev-835-runtime.json](../runs/phase_k7/dev-835-runtime.json) · [dev-836-runtime.json](../runs/phase_k7/dev-836-runtime.json)

---

## 1. Per-Seed Gate Matrix (`832–836`)

| Seed | `G-K7-1a` (K.6 Reuse) | `G-K7-1b` (L1 EM) | `G-K7-1c` (Audit/K701) | `G-K7-2` (L2 Neg/Recomb) | `G-K7-3a` (L3a Flip) | `G-K7-3b` (L3b Fast-Map) | `T1_feedback_curriculum` (Att / Eval) | L2 Exp. Err | L3a Lex Drift | Parse Median (µs) |
|---|---|---|---|---|---|---|---:|---:|---:|---:|
| `832` (gate) | Pass | Pass | Pass | Pass | Pass | Pass | `39` / `1.000` | `0` | `0.0` | `60.53` |
| `833` (dev) | Pass | Pass | Pass | Pass | Pass | Pass | `39` / `1.000` | `0` | `0.0` | `64.75` |
| `834` (dev) | Pass | Pass | Pass | Pass | Pass | Pass | `39` / `1.000` | `0` | `0.0` | `60.62` |
| `835` (dev) | Pass | Pass | Pass | Pass | Pass | Pass | `39` / `1.000` | `0` | `0.0` | `60.79` |
| `836` (dev) | Pass | Pass | Pass | Pass | Pass | Pass | `39` / `1.000` | `0` | `0.0` | `60.90` |
| **Pooled (`5/5`)** | **5/5** | **5/5** | **5/5** | **5/5** | **5/5** | **5/5** | **`195` / `1.000`** | **`0`** | **`0.0`** | **`60.79` med** |

---

## 2. Pooled Stratum & Control Summary (`832–836`)

- **World L1 (`G-K7-1`):**
  - `T1_trajectory` (primary EM), `T1_goal_spec`, `enum_4dir_shared_lex`, and `T1_feedback_curriculum` (`goal_visible = 0`, `39` attempts/seed, `18` solved templates/seed) all scored **`1.000`** on `grounding` (`60/60`), `minimal_pairs` (`40/40` both-correct, `80/80` single-member), `heldout_verb_count` (`30/30`), and `cross_context_holdout` (`40/40`).
  - `enum_4dir_shared_lex` matched EM on every held-out L1 stratum; L1 results therefore support **shared lexical bindings across clause positions** rather than an accuracy benefit from EM over 4-direction enumeration.
  - `T1_no_scaffold` (`goal_visible = 0`, mixed 1- and 2-clause, 1 try/ep) obtained `6/36` solved labels per seed (`30/180` pooled) and scored `10/60` (`0.167`) on `grounding` and `0.000` on all structural strata across all `5` seeds. Comparing `T1_feedback_curriculum` against `T1_no_scaffold` measures the **combined package** of simple-to-complex curriculum ordering, bounded retries, and model-ranked proposals—it does not isolate curriculum order alone.
- **World L2 (`G-K7-2`):** **`1.000`** across all `5` seeds on `l2_grounding` (`40/40`), `l2_negation_pairs` (`20/20` both-correct, `40/40` single-member), `l2_cross_task_recomb` (`20/20` for `put 3 ...`), and `l2_heldout_neg_put` (`20/20` for `put + not`), with **`0` expensive errors** and **`max |Δθ_cnt| = 0.0`** on the frozen K.6 counter (`821`, `21/21` direct probes). *Scope precision:* the L2 executor combines the **frozen K.6 counter** with a **newly fitted ridge visual classifier on K.5-style familiar-room features** (not a loaded K.5 checkpoint), and `L2LearnerFeedback` supplies **structured outcome summaries** (including the simulator's exact deposit count). These results therefore support learning negation and numeral recombination from structured outcome summaries with that executor, rather than frozen K.5 checkpoint reuse or grounding from raw sensory traces.
- **World L3a (`G-K7-3a`):** With `freeze_lex = 1` (`max |Δθ_lex| = 0.0` on all `5` seeds), `theta_struct` flipped cleanly to head-final `[N, V]` and `SEQ_REV`, scoring **`1.000`** on all `4` L3a strata (`60/60` grounding, `40/40` minimal pairs, `30/30` held-out verb×count, `40/40` cross-context).
- **World L3b (`G-K7-3b`):** Pooled across `5 seeds × 4 counterbalanced folds = 20 folds`: **`0/80` zero-shot** $\to$ **`80/80` (`1.000`)** post-update on unseen counted & multi-clause instructions, with **`1.000` familiar-word retention** and `0.0` drift on existing lexical rows and `theta_struct`.
- **Static audit & persistence:** `0` violations on `src/phase_k7_core/`; `K701` checkpoint `17,944 B` round-trips bit-exact (`max |Δθ| = 0.0`) on every seed.

---

## 3. Measured Computation (Cost Ledger)

All development runs executed single-threaded on CPU (`OPENBLAS_NUM_THREADS=1`, `workers=1`, `threads=1`):

| Label | Status | Wall s | CPU s | Peak child RSS KiB |
|---|---:|---:|---:|---:|
| `k7-dev-833` | 0 | `5.607` | `5.433` | `316,672` |
| `k7-dev-834` | 0 | `5.396` | `5.202` | `316,056` |
| `k7-dev-835` | 0 | `5.419` | `5.243` | `316,248` |
| `k7-dev-836` | 0 | `5.521` | `5.348` | `316,472` |
| **Dev validation subtotal (4 runs)** | — | **`21.942`** | **`21.227`** | **`316,672`** |
| **Phase K.7 cumulative total (16 ledgered runs)** | — | **`63.821`** | **`60.977`** | **`317,760`** |

*(Note: development runs `833–836` executed on a dirty working tree. Smoke seed `837` is gated by `--mode smoke` in [phase_k7_dev_validation.py](../experiments/phase_k7_dev_validation.py), which enforces a clean git tree, records source SHA-256 hashes, and exits non-zero if any gate fails.)*

**Next handoff:** Commit the clean K.7 implementation & reports, then await explicit human approval before running **smoke seed `837`** (`838–842` remain unburned confirmation seeds).
