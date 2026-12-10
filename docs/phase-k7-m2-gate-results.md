# Phase K.7 Milestone 2 — Gate Seed `832` Results (`G-K7-2`, `G-K7-3a`, `G-K7-3b`)

Gate seed `832`, 2026-12-10. Scope is [K.7 Milestone 2 Contract](phase-k7-m2-world-gate-contract.md) and [K.7 Agent Design](phase-k7-agent-design.md). Development seeds `833–836`, smoke seed `837`, and confirmation seeds `838–842` remain unburned.

- **Deterministic scientific receipt:** [m2-gate-832.json](../runs/phase_k7/m2-gate-832.json)
- **Separate runtime receipt:** [m2-gate-832-runtime.json](../runs/phase_k7/m2-gate-832-runtime.json)
- **Execution ledger:** [cost-ledger.jsonl](../runs/phase_k7/cost-ledger.jsonl)

---

## 1. Gate Summary (`832`)

| Gate | Status | Key Evidence |
|---|---|---|
| **`G-K7-2`** (World L2 Negation + Roles + L1$\times$L2 Recombination) | **Pass** | `1.000` on `l2_grounding` (`8/8`), `l2_negation_pairs` (`4/4` both-correct, `8/8` single-member), `l2_cross_task_recomb` (`4/4`), and `l2_heldout_neg_put` (`4/4`); `0` expensive errors; `max |Δθ_cnt| = 0.0` on frozen K.6 counter. |
| **`G-K7-3a`** (World L3a Shared-Lexicon Grammar Flip) | **Pass** | With `freeze_lex = 1` (`max |Δθ_lex| = 0.0`), `struct_vc_prob` flips to `[0.0014, 0.9986]` and `struct_seq_prob` flips to `[0.0035, 0.9965]`; achieves `1.000` across all `4` L3a strata (`grounding` `12/12`, `minimal_pairs` `8/8` both-correct, `heldout_verb_count` `6/6`, `cross_context_holdout` `8/8`). |
| **`G-K7-3b`** (World L3b Counterbalanced 1–2 Shot Fast-Mapping) | **Pass** | Across all `4` counterbalanced action folds: `0/16` zero-shot pre-update $\to$ **`16/16` (`1.000`)** post-update on unseen counted & multi-clause instructions; `1.000` familiar-word retention (`grounding` & `minimal_pairs`) with `max |Δθ_existing_lex| = 0.0` and `max |Δθ_struct| = 0.0`. |
| **Static Audit & Persistence** | **Pass** | `0` violations on `src/phase_k7_core/`; `K701` checkpoint `17,944 B` round-trips bit-exact (`sha256 = 8aa45f55...`); `21/21` unit tests pass. |

---

## 2. Detailed Findings

1. **World L2 true negation & cross-task numeral recombination:**
   - Learned `struct_mr_prob = [0.9979, 0.0021]` (`[MOD, ROLE]`) and `struct_neg_prob = [0.9938, 0.0062]` (prefix `NEG` attaching right) from the `24` L2 T1 `L2LearnerFeedback` structured outcome summaries (`em_init_ll = -133.19 -> em_final_ll = -3.52`).
   - The L2 executor uses the **frozen K.6 counter** (`max |Δθ_cnt| = 0.0`) together with a **newly fitted ridge visual classifier on K.5-style familiar-room features** (not a loaded K.5 checkpoint), and `L2LearnerFeedback` includes the simulator's exact deposit count; results therefore support learning negation and numeral recombination from structured outcome summaries with that executor.
   - Solved both held-out `light` negation minimal pairs (`[pick, light, not, key]` $\to$ `light ball` vs. `[pick, not, light, key]` $\to$ `heavy key`, and `[pick, light, not, ball]` $\to$ `light key` vs. `[pick, not, light, ball]` $\to$ `heavy ball`) with `0` expensive errors.
   - Recombined numeral `three` grounded **only in L1** (`move_fwd 3`) with `put` (`l2_cross_task_recomb = 4/4`) and recombined `not` grounded **only in `pick`** with `put` (`l2_heldout_neg_put = 4/4`), where all Stage 1 L2 baselines scored `0.000`.
2. **World L3a pure grammar-order isolation:**
   - Locking `freeze_lex = 1` (`max |Δθ_lex| = 0.0`) after `reset_struct()` proves the exact same `K7LanguageModel` acquires head-final `[N, V]` and order-reversing `SEQ_REV` clause execution purely in `theta_struct` without modifying a single lexical weight.
3. **World L3b fast-mapping & transparent structure-reset diagnostic:**
   - Primary L3b jumped from `0/16` zero-shot to `16/16` (`4/4` on every counterbalanced fold) after `2` scaffolded episodes (`[tok_new, 1]`, `[tok_new, 2]`) with `0.0` drift on all familiar tokens and `theta_struct`.
   - *Diagnostic note on `structure_reset_control`:* On head-initial L1 (`d_vc = 0, d_seq = 0`), resetting `struct_vc_dir` and `struct_seq_dir` to uniform `[0.5, 0.5]` still scored `16/16` (and `1.000` on familiar commands) because deterministic lexicographic tie-breaking prefers `(d_vc = 0, d_seq = 0)` on exact `float64` ties—which happens to coincide with L1's grammar. Reporting familiar-command performance alongside the reset control cleanly exposes this tie-break coincidence (on L3a's `(1, 1)` grammar, uniform reset + `0`-first tie-breaking would flip `d_seq` to `0` and fail multi-clause execution).

---

## 3. Measured Computation (Single-Thread CPU, Gate Seed `832`)

Named phases from [m2-gate-832-runtime.json](../runs/phase_k7/m2-gate-832-runtime.json):

| Phase | Wall s |
|---|---:|
| `k6_counter_prep` (K.6 World A on seed `821`) | `1.119481` |
| `l1_foundation_fit` (`36` T1 episodes + `15` EM iters) | `0.019671` |
| `l2_fit_and_eval` (`24` T1 + `15` EM iters + `24` eval eps) | `0.084038` |
| `l3a_grammar_flip` (`36` flipped T1 + `15` EM iters + `42` eval eps) | `0.028487` |
| `l3b_fast_mapping` (`4` folds × primary & reset + full L1 retention) | `0.085692` |

Ledgered runs in [cost-ledger.jsonl](../runs/phase_k7/cost-ledger.jsonl) for Milestone 2 core evaluation:

| Label | Status | Wall s | CPU s | Peak child RSS KiB |
|---|---:|---:|---:|---:|
| `k7-m2-all-units` (`21/21` pass) | 0 | `6.960` | `6.778` | `317,760` |
| `k7-m2-gate-832` (all gates pass) | 0 | `3.437` | `3.254` | `309,396` |
| **Milestone 2 core subtotal (2 runs)** | — | **`10.397`** | **`10.032`** | **`317,760`** |
| **Phase K.7 cumulative total (10 runs)** | — | **`33.577`** | **`31.804`** | **`317,760`** |

**Next handoff:** Run development-seed validation across `833–836` (now that all `21/21` unit tests, static audit, and gate seed `832` passed cleanly) before considering smoke seed `837`.
