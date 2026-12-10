# Phase K.7 Milestone 1 — Gate Seed `832` Results (`G-K7-1`)

Gate seed `832`, 2026-12-10. Scope is [K.7 Milestone 1 World L1 and Gate Contract](phase-k7-l1-world-gate-contract.md) and [K.7 Agent Design](phase-k7-agent-design.md). Development seeds `833–836`, smoke seed `837`, and confirmation seeds `838–842` remain unburned.

- **Deterministic scientific receipt:** [l1-gate-832.json](../runs/phase_k7/l1-gate-832.json)
- **Separate runtime receipt:** [l1-gate-832-runtime.json](../runs/phase_k7/l1-gate-832-runtime.json)
- **Execution ledger:** [cost-ledger.jsonl](../runs/phase_k7/cost-ledger.jsonl)

---

## 1. Gate Summary (`832`)

| Gate | Status | Key Evidence |
|---|---|---|
| **`G-K7-1a`** (Frozen K.6 Skill Reuse) | **Pass** | Frozen K.6 World A counter (`821`, `21/21` direct one-hot probes, `params_sha256 = 9649a1f9...`) passes `1.000` on all `4` L1 strata with `max |Δθ_cnt| = 0.0`. |
| **`G-K7-1b`** (Primary Comprehension) | **Pass** | `T1_trajectory` achieves `1.000` on `grounding` (`12/12`), `minimal_pairs` (`8/8` both-correct), `heldout_verb_count` (`6/6`), and `cross_context_holdout` (`8/8`)—beating `ordered_template_factored_l1` (`0.000` cross-context, `0.375` minimal pairs). |
| **`G-K7-1c`** (Persistence & Audit) | **Pass** | `0` static language-independence violations on `src/phase_k7_core/`; `K701` checkpoint `17,944 B` (`< 64 KiB`) round-trips bit-exact (`sha256 = ff39de75...`, `max |Δθ| = 0.0`); `13/13` unit tests pass. |

---

## 2. Stage 2 Arm Comparison (Gate Seed `832`, Frozen K.6 Counter Executor)

| Arm | T1 Attempts | Solved T1 Labels | Unique Templates | `grounding` (`12`) | `minimal_pairs` both / single (`8` / `16`) | `heldout_verb_count` (`6`) | `cross_context_holdout` (`8`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `stage0b_k6_oracle` | — | — | — | `1.000` (12) | `1.000` (8) / `1.000` (16) | `1.000` (6) | `1.000` (8) |
| **`T1_trajectory` (Primary EM)** | 36 | 36 | 18 | **`1.000`** (12) | **`1.000`** (8) / **`1.000`** (16) | **`1.000`** (6) | **`1.000`** (8) |
| `T1_goal_spec` (Direct `ctrl_goal`) | 36 | 36 | 18 | `1.000` (12) | `1.000` (8) / `1.000` (16) | `1.000` (6) | `1.000` (8) |
| `enum_4dir_shared_lex` (4-dir comparator) | 36 | 36 | 18 | `1.000` (12) | `1.000` (8) / `1.000` (16) | `1.000` (6) | `1.000` (8) |
| `T1_no_scaffold` (`goal_visible = 0`, 1 try/ep) | 36 | 6 | 4 | `0.167` (2) | `0.000` (0) / `0.000` (0) | `0.000` (0) | `0.000` (0) |
| **`T1_feedback_curriculum`** (`goal_visible = 0`, simple $\to$ complex) | **39** (`30` + `9`) | **18** | **18** | **`1.000`** (12) | **`1.000`** (8) / **`1.000`** (16) | **`1.000`** (6) | **`1.000`** (8) |
| *Stage 1 Ref: `ordered_template_factored_l1`* | 36 | 36 | 18 | `1.000` (12) | `0.375` (3) / `0.625` (10) | `1.000` (6) | `0.000` (0) |

### Scientific & Diagnostic Findings
1. **What drives L1 generalization (`enum_4dir_shared_lex` vs. EM):** On L1's supplied 4-direction frame, `enum_4dir_shared_lex` also reaches `1.000` across all `4` strata (selecting `d_vc = 0, d_seq = 0` with T1 log-likelihood `-15.88` vs. `-77.94`, `-116.03`, `-116.03` for the wrong directions). Thus, **role-factorized sharing of lexical bindings across clause positions** accounts for the `0.000 -> 1.000` jump over `ordered_template_factored_l1`, while iterative EM improves T1 data log-likelihood (`-11.79` vs. `-15.88`) by resolving ambiguous splits on merged same-verb traces—and scales cleanly once L2/L3 add modifier/negation attachment.
2. **Merged vs. unmerged traces (`T1_trajectory` vs. `T1_goal_spec`):** Decode agreement between `T1_trajectory` and `T1_goal_spec` is **`4/4`** on merged same-verb T1 episodes (`FWD 1 then FWD 2`, `FWD 2 then FWD 1`) and **`32/32`** on unmerged episodes. EM's uniform split marginalization loses zero accuracy from missing clause boundaries (`em_final_ll = -11.79` vs. `-9.01`).
3. **Empirical `TOK_3` grounding trajectory:** Starting from position-independent co-occurrence initialization (`P(COUNT=3 | TOK_3) = 0.323`), within-utterance alignment competition raises `P(COUNT=3 | TOK_3)` to `0.560` at iteration `1`, `0.631` at iteration `2`, and `0.630769` at iterations `3..5` (matching the Dirichlet-smoothed fixed point `2.05 / (2 + 25 × 0.05) = 0.630769`), while `struct_vc_prob = [0.9986, 0.0014]` and `struct_seq_prob = [0.9965, 0.0035]`.
4. **Joint-attention scaffolding vs. sparse feedback (`T1_no_scaffold` vs. `T1_feedback_curriculum`):** With `goal_visible = 0` and `1` attempt per episode (`36` attempts, mixed 1- and 2-clause), `T1_no_scaffold` obtains only `6/36` solved labels (`4` unique templates) and scores `0.167` on `grounding` and `0.000` on all structural strata. By contrast, **`T1_feedback_curriculum`** (still `goal_visible = 0` with zero `ctrl_goal` ever, but ordered simple 1-clause $\to$ complex 2-clause with bounded retries and model-ranked untried proposals) solves all `9` 1-clause templates in `30` attempts (`~3.3` tries/template) and then solves all `9` 2-clause templates in **`9` attempts (`1.0` try/template)**—reaching **`1.000` across all `4` evaluation strata** in just **`39` total attempts**!

---

## 3. Measured Computation (Single-Thread CPU, Gate Seed `832`)

Named phases from [l1-gate-832-runtime.json](../runs/phase_k7/l1-gate-832-runtime.json) (`workers=1`, `threads=1`, `OPENBLAS_NUM_THREADS=1`):

| Phase | Wall s |
|---|---:|
| `k6_counter_prep` (K.6 World A on seed `821`) | `1.151519` |
| `stage0b_k6_oracle` (`42` eval episodes) | `0.005597` |
| `t1_trajectory_init` (co-occurrence + normalization) | `0.001189` |
| `t1_trajectory_em_fit` (`15` EM iterations) | `0.014941` |
| `t1_trajectory_eval` (`42` eval episodes) | `0.008741` |
| `t1_goal_spec_fit_eval` | `0.023110` |
| `enum_4dir_selection_eval` | `0.013473` |
| `t1_no_scaffold_explore_eval` | `0.022116` |

- **Warmed-up parse latency (`parse_latency_bench`):** `50` warmup repeats, `200` measured repeats × `42` eval utterances $\implies$ median **`60.533 µs/utterance`**, IQR **`0.607 µs/utterance`**.

Ledgered runs in [cost-ledger.jsonl](../runs/phase_k7/cost-ledger.jsonl) for Stage 2:

| Label | Status | Wall s | CPU s | Peak child RSS KiB |
|---|---:|---:|---:|---:|
| `k7-l1-core-units` (import name fix) | 1 | `2.089` | `1.913` | `294,912` |
| `k7-l1-core-units` (`13/13` pass) | 0 | `4.045` | `3.862` | `311,540` |
| `k7-l1-gate-832` (all gates pass) | 0 | `3.972` | `3.784` | `308,716` |
| **Stage 2 subtotal (3 runs)** | — | **`10.106`** | **`9.559`** | **`311,540`** |
| **Phase K.7 cumulative total (6 runs)** | — | **`16.387`** | **`15.325`** | **`311,540`** |

**Next handoff:** Validate `G-K7-1` across dev seeds `833–836`, or proceed to **Milestone 2 (World L2 true negation/roles + World L3 shared-lexicon grammar flip & counterbalanced fast-mapping)**.
