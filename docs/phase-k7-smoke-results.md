# Phase K.7 Smoke Results (`seed 837`)

**Smoke seed `837` passed all six gates.** It ran once on clean commit `b50ed6cfb79b89bba23a4bb0ee9112a30b31b7cf` (`dirty = false`) after all `21/21` startup unit tests and the static language-independence audit (`0` violations) passed. Confirmation seeds **`838–842` remain unburned**.

---

## 1. Source Lock and Gates

| Core / Runner File | SHA-256 |
|---|---|
| `src/phase_k7_core/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/phase_k7_core/executor.py` | `94be7499c72dc23a9e556c8613ae468af401ac3066b19d658dd1e28cec843ba1` |
| `src/phase_k7_core/interface.py` | `ea3de0c915ebccb5ad92db8556b2a2c7cfd1d0c4a2f4d0de66e337678ab9e7cb` |
| `src/phase_k7_core/model.py` | `944845bb90619a78888de3098c18a04bdbbea32f805ef6fe30f1e77a6190552f` |
| `src/phase_k7_core/persist.py` | `f700e9915dd1faef0d7cd4eda477127cad00ae13ef1e030275e3bbd2377ee0c1` |
| `experiments/phase_k7_dev_validation.py` | `a2e6d48eadb966df8d91fb584c4a355a9f2c5da34d6e8e19343c91cbaa3fe51b` |

| Gate | Result |
|---|---|
| `G-K7-1a` (Frozen K.6 Counter Skill Reuse) | **Pass** |
| `G-K7-1b` (L1 Primary Comprehension) | **Pass** |
| `G-K7-1c` (Static Audit & `K701` Persistence) | **Pass** |
| `G-K7-2` (L2 True Negation & L1$\times$L2 Recombination) | **Pass** |
| `G-K7-3a` (L3a Shared-Lexicon Grammar Flip) | **Pass** |
| `G-K7-3b` (L3b Counterbalanced Fast-Mapping) | **Pass** |

---

## 2. World Results (`seed 837`)

### 2.1 World L1 (Frozen K.6 Counter `821`, `21/21` Direct Probes, `max |Δθ_cnt| = 0.0`)

| Arm | Attempts | Solved T1 | `grounding` (`12`) | `minimal_pairs` both (`8`) | `heldout_verb_count` (`6`) | `cross_context_holdout` (`8`) |
|---|---:|---:|---:|---:|---:|---:|
| `T1_trajectory` (Primary EM) | 36 | 36 | `1.000` (12) | `1.000` (8) | `1.000` (6) | `1.000` (8) |
| `T1_goal_spec` | 36 | 36 | `1.000` (12) | `1.000` (8) | `1.000` (6) | `1.000` (8) |
| `enum_4dir_shared_lex` | 36 | 36 | `1.000` (12) | `1.000` (8) | `1.000` (6) | `1.000` (8) |
| `T1_feedback_curriculum` (`goal_visible=0`) | 39 | 18 | `1.000` (12) | `1.000` (8) | `1.000` (6) | `1.000` (8) |
| `T1_no_scaffold` (`goal_visible=0`, 1 try/ep) | 36 | 6 | `0.167` (2) | `0.000` (0) | `0.000` (0) | `0.000` (0) |

### 2.2 World L2, L3a, and L3b

- **World L2:** `l2_grounding = 8/8`, `l2_negation_pairs = 4/4` both-correct (`8/8` single-member), `l2_cross_task_recomb = 4/4`, `l2_heldout_neg_put = 4/4`, **`0` expensive errors**, **`max |Δθ_cnt| = 0.0`**. *(Executor uses frozen K.6 counter + newly fitted ridge visual classifier on K.5-style features; learner trains on structured outcome summaries.)*
- **World L3a (Shared-Lexicon Grammar Flip):** `freeze_lex_max_delta = 0.0`, `struct_vc_prob = [0.0014, 0.9986]`, `struct_seq_prob = [0.0035, 0.9965]`, `1.000` across all `4` L3a strata.
- **World L3b (4 Counterbalanced Folds):** `0/16` zero-shot $\to$ **`16/16` (`1.000`)** post-update, `1.000` familiar-word retention, `0.0` drift on existing lexical rows and `theta_struct`.
- **Checkpoints (`K701`):** `17,944 B` each; exact SHA-256 round-trip (`L1: 654099f9...`, `L2: 0f0af05d...`), `max |Δθ| = 0.0`.

---

## 3. Measured Computation

Single CPU worker, single BLAS thread (`OPENBLAS_NUM_THREADS=1`):

| Ledger Label | Wall s | CPU s | Peak child RSS KiB | Exit |
|---|---:|---:|---:|---:|
| `k7-smoke-startup-units` (`21/21`) | `7.026` | `6.849` | `316,280` | `0` |
| `k7-smoke-837` | `5.621` | `5.436` | `315,908` | `0` |

- **Parse latency (`R = 200` repeats × `42` utterances, `50` warmup):** median **`65.512 µs/utterance`**, IQR **`0.584 µs/utterance`**.

## 4. Receipts

- [Deterministic smoke receipt](../runs/phase_k7/smoke-837.json)
- [Smoke runtime](../runs/phase_k7/smoke-837-runtime.json) · [Process & source-hash receipt](../runs/phase_k7/smoke-837-process.json)
- [Execution ledger](../runs/phase_k7/cost-ledger.jsonl)
