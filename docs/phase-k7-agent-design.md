# Phase K.7 Agent Design — Cross-Situational Lexical Grounding, Unified Role-Factorized EM, and Frozen K.6 Counter Reuse (`src/phase_k7_core/`)

**Proposed** 2026-12-10. **Revised** 2026-12-10 (after review). **Status** Pre-implementation design specification following the frozen [K.7 Milestone 1 World L1 and Gate Contract](phase-k7-l1-world-gate-contract.md) and [Milestone 1 Baseline Report](phase-k7-l1-baseline-report.md).
**Governing Rules:** [language-independent-architecture.md](language-independent-architecture.md), [computation-reporting.md](computation-reporting.md), [literature-review.md](literature-review.md), and [prior-work.md](prior-work.md).
**Historical Freeze Integrity:** `src/phase_k4_core/`, `src/phase_k5_core/`, and `src/phase_k6_core/` remain untouched and read-only; Phase K.7 lives in a new package `src/phase_k7_core/` with its own static language-independence audit.

---

## 1. Scope: Supplied Frame vs. Learned Structure

To make attribution exact, we separate what World L1 supplies from what `src/phase_k7_core/` learns from T1 examples:

- **Supplied by the L1 frame:**
  1. Two-token clause arity (`len = 2`) and the five-token binary connective frame `[span_L (2), conn (1), span_R (2)]` (`len = 5`, which fixes the connective slot at index `2` in L1);
  2. Declared embodied semantic inventory (`ACTION` over observed opaque actions, `COUNT` over `1..8`, `CONN` identity, and reserved L2 `MOD`/`ROLE`/`NEG`).
- **Learned from T1 examples (`LearnerEpisodeFeedback` only, zero `ctrl_goal` access):**
  1. **Shared lexical bindings (`theta_lex`):** Which opaque token ID maps to which embodied action, count, or connective identity—shared across standalone, left-clause, and right-clause positions;
  2. **Global grammar direction (`theta_struct`):**
     - Within-clause verb–count direction $d_{\text{vc}} \in \{0=\text{VC}, 1=\text{CV}\}$;
     - Inter-clause execution order $d_{\text{seq}} \in \{0=\text{FWD}, 1=\text{REV}\}$.

**Cheap non-EM comparator (`enum_4dir_shared_lex`):**
- Stage 1's slot-specific baselines (`ordered_template_factored_l1`) already isolate the value of sharing lexical bindings across clause positions (`0.000` on `cross_context_holdout`).
- To test **what iterative EM adds** over simple hypothesis enumeration within the supplied frame, Stage 2 includes `enum_4dir_shared_lex`: it enumerates all `4` fixed direction combinations $(d_{\text{vc}}, d_{\text{seq}}) \in \{0, 1\}^2$, fits shared per-token lexical tables directly by aligned counting on T1 episodes (using uniform split weights on merged same-verb traces), and selects the combination with highest T1 data log-likelihood using **T1 evidence alone**.

---

## 2. Cleanly Factored Parameter Blocks & Freeze/Reset Controls (`K701`)

Connective **identity** (`ROLE_CONN`, lexical) is strictly factored from clause **execution direction** (`struct_seq_dir`, structural). Lexical parameters are normalized **per token row** $P(\text{meaning} \mid \text{tok} = v)$ over `M_MAX = 25` meanings (`0..15` actions, `16..23` counts `1..8`, `24` = `ROLE_CONN`), so adding a new synonym row `v_new` in L3b leaves every existing token's distribution bit-for-bit unchanged (`max |Δθ_lex_existing| = 0.0`) with zero replay required.

| Block | Array | Shape & Dtype | Bytes | Semantics & Control Ownership |
|---|---|---|---:|---|
| Vocabulary | `vocab_ids` | `(64,) int64` | 512 | Maps opaque token IDs $\leftrightarrow$ dense index `v ∈ [0..63]` (`0` = empty) |
| Embodied acts | `action_ids` | `(16,) int64` | 128 | Maps observed opaque action IDs $\leftrightarrow$ dense index `a ∈ [0..15]` |
| **`theta_lex`** | `lex_logp` | `(64, 25) float64` | 12,800 | Row-normalized $\log P(m \mid \text{tok}=v)$ (`sum_m exp(lex_logp[v, m]) == 1` for active `v`) |
| **`theta_lex`** *(L2 reserved)* | `lex_l2_logp` | `(64, 8) float64` | 4,096 | Reserved for L2 `(MOD, ROLE, NEG)` predicates in `K701` |
| **`theta_struct`** | `struct_vc_dir` | `(2,) float64` | 16 | Normalized $\log P(d_{\text{vc}})$: `0 = [ACTION, COUNT]`, `1 = [COUNT, ACTION]` |
| **`theta_struct`** | `struct_seq_dir` | `(2,) float64` | 16 | Normalized $\log P(d_{\text{seq}})$: `0 = SEQ_FWD (L; R)`, `1 = SEQ_REV (R; L)` |
| **`theta_struct`** *(L2 reserved)* | `struct_l2_dir` | `(4,) float64` | 32 | Reserved for L2 `(MOD, ROLE)` and `NEG` attachment direction |
| **Frozen K.6 skill** | `k6_counter_params` | `(5,) float64` | 40 | Frozen K.6 learned counter `[α, u+, u-, u0, β_stop]` (read-only during K.7) |
| Control flags | `flags` | `(5,) int64` | 40 | `[freeze_struct, freeze_lex, freeze_existing_lex, n_vocab, n_actions]` |

- **Total persistent checkpoint size:** **`17,680 B` (`< 18 KiB`)**, persisted as raw binary `K701` (`magic = b"K701"`, exact SHA-256 round-trip, `max |Δθ| = 0.0`).
- **Exact control semantics:**
  - `freeze_struct = 1`: locks `struct_vc_dir`, `struct_seq_dir`, `struct_l2_dir` bit-for-bit (`max |Δθ_struct| = 0.0`).
  - `reset_struct()`: resets **only** `struct_vc_dir` and `struct_seq_dir` to `[log 0.5, log 0.5]`; touches **zero** lexical arrays.
  - `freeze_existing_lex = 1` (L3b fast-mapping): locks `lex_logp[:n_vocab_prev, :]` bit-for-bit (`max |Δθ_lex_existing| = 0.0`), updating only newly registered token rows.
  - `k6_counter_params` is **always frozen** during K.7 (`max |Δθ_cnt| = 0.0`).

---

## 3. Unified Probabilistic Model for Both Fitting and Decoding

Both EM fitting and decoding use the **exact same utterance-level joint score** with a **single grammar-level verb–count direction** $d_{\text{vc}} \in \{0, 1\}$ (counted **once** per utterance, never twice in 2-clause utterances) and a **single execution-order variable** $d_{\text{seq}} \in \{0, 1\}$.

### 3.1 Utterance-Level Log-Score (Shared by E-Step and Decoder)

Let $\phi_{\text{clause}}(u, w;\, a, n, d_{\text{vc}})$ be the lexical log-score of a 2-token span $[u, w]$ assigned to `(ACTION=a, COUNT=n)` under direction $d_{\text{vc}}$:
$$\phi_{\text{clause}}(u, w;\, a, n, d_{\text{vc}}) = \begin{cases} \text{lex\_logp}[u, a] + \text{lex\_logp}[w, 16 + n - 1] & \text{if } d_{\text{vc}} = 0 \text{ (VC)}, \\ \text{lex\_logp}[u, 16 + n - 1] + \text{lex\_logp}[w, a] & \text{if } d_{\text{vc}} = 1 \text{ (CV)}. \end{cases}$$

- **1-clause utterance** `seq = [t_0, t_1]`, goal `[(a, n)]`, direction $d_{\text{vc}} \in \{0, 1\}$:
  $$S_1(\text{seq};\, a, n, d_{\text{vc}}) = \text{struct\_vc\_dir}[d_{\text{vc}}] + \phi_{\text{clause}}(t_0, t_1;\, a, n, d_{\text{vc}}).$$
- **2-clause utterance** `seq = [t_0, t_1, t_2, t_3, t_4]`, goal `[(a_0, n_0), (a_1, n_1)]`, directions $(d_{\text{vc}}, d_{\text{seq}}) \in \{0, 1\}^2$:
  $$S_2(\text{seq};\, (a_0, n_0), (a_1, n_1), d_{\text{vc}}, d_{\text{seq}}) = \text{struct\_vc\_dir}[d_{\text{vc}}] + \text{struct\_seq\_dir}[d_{\text{seq}}] + \text{lex\_logp}[t_2, 24] + \phi_{\text{clause}}(t_0, t_1;\, a_{\pi_0}, n_{\pi_0}, d_{\text{vc}}) + \phi_{\text{clause}}(t_3, t_4;\, a_{\pi_1}, n_{\pi_1}, d_{\text{vc}}),$$
  where $(\pi_0, \pi_1) = (0, 1)$ for $d_{\text{seq}} = 0$ (`SEQ_FWD`) and $(1, 0)$ for $d_{\text{seq}} = 1$ (`SEQ_REV`).

**Decoding (exact MAP under the identical model):**
- Given 1-clause `seq`: return $\arg\max_{(a, n, d_{\text{vc}})} S_1(\text{seq};\, a, n, d_{\text{vc}})$.
- Given 2-clause `seq`: return $\arg\max_{((a_0, n_0), (a_1, n_1), d_{\text{vc}}, d_{\text{seq}})} S_2(\text{seq};\, (a_0, n_0), (a_1, n_1), d_{\text{vc}}, d_{\text{seq}})$ (using a single shared $d_{\text{vc}}$ across both clauses!).
- **Deterministic tie-breaking:** On exact `float64` equality, prefer lowest `(d_vc, d_seq, a_0, n_0, a_1, n_1)` lexicographically.

### 3.2 Initialization, Split Prior, Symmetry Breaking, and EM Updates

1. **Trace-to-event extraction & split prior:**
   - Filter `realized_event_trace` to `succeeded == 1` and run-length encode consecutive identical actions into $E = [(a_1, n_1), \dots, (a_m, n_m)]$.
   - For a 2-clause utterance (`len(seq) == 5`) whose trace merged into a single run $E = [(a_1, n_{\text{tot}})]$ with $n_{\text{tot}} \ge 2$ (e.g., `FWD 2 then FWD 1` $\to$ `[(FWD, 3)]`), the E-step sums over all valid positive splits $(n_L, n_R)$ with $n_L, n_R \ge 1, n_L + n_R = n_{\text{tot}}$ under a **uniform split prior** $P_{\text{split}}(n_L, n_R \mid n_{\text{tot}}) = \frac{1}{n_{\text{tot}} - 1}$.
2. **Initialization (Iteration 0 — Smoothed Cross-Situational Co-Occurrence):**
   - Accumulate position-independent co-occurrence counts `co[v, m]` between each token `v` appearing in a solved episode and each meaning `m` occurring in that episode's unmerged event blocks (plus `ROLE_CONN` for tokens appearing in `len(seq) == 5` episodes), then row-normalize `lex_logp[v, :] = log((co[v, :] + alpha_0) / sum_m (co[v, m] + alpha_0))` with `alpha_0 = 0.1`.
   - Initialize `struct_vc_dir = [log 0.5, log 0.5]` and `struct_seq_dir = [log 0.5, log 0.5]`.
   - **Symmetry-breaking analysis:** On a single isolated 1-clause example `[t_0, t_1] -> (a, n)` with no other episodes, `co[t_0, :] == co[t_1, :]` and uniform `struct_vc_dir` produce an exact tie between $d_{\text{vc}} = 0$ and $d_{\text{vc}} = 1$. Across multi-episode T1 sets where actions vary across counts (`FWD` with `1, 2, 3`; `1, 2` across `FWD, BWD, TL, TR`), `co[t_act, a] > co[t_act, n]` and `co[t_cnt, n] > co[t_cnt, a]`, which breaks the position-level symmetry automatically in Iteration 1 without any position bias! On `[TOK_FWD, TOK_3]`, `TOK_FWD` has higher `P(FWD | TOK_FWD)` than `P(3 | TOK_FWD)`, which is predicted to break the tie for `TOK_3 -> 3` via within-utterance alignment competition (treated as an **empirical prediction to verify on gate seed `832`**, not an assumed theorem).
   - **Competition scope:** The E-step imposes **within-utterance alignment competition** (each token occurrence explains one semantic slot in that utterance's latent alignment); no global cross-vocabulary exclusivity penalty is added, preserving synonym compatibility for L3b.
3. **E-Step & M-Step (`I_EM = 15` iterations):**
   - **E-step:** For each solved episode, compute exact posterior $q(z)$ over its `2` (1-clause) or `4 × (#splits)` (2-clause) latent alignments using $S_1$ / $S_2 + \log P_{\text{split}}$ and `softmax`.
   - **M-step:** Accumulate expected fractional counts `E_lex[v, m]`, `E_vc_dir[d]`, and `E_seq_dir[d]` across all solved episodes, then normalize in log-space with Dirichlet smoothing `alpha = 0.05` (respecting `freeze_struct`, `freeze_lex`, and `freeze_existing_lex`).

---

## 4. Genuine Frozen K.6 Learned Counter Reuse

Milestone 1's `execute_opaque_clauses` used an exact scalar accumulator (`count += float(succeeded)`). To distinguish **executor correctness** from **reuse of the learned K.6 counter**, K.7 evaluates **both**:

1. **`oracle_scalar_executor` (reference correctness oracle):** Exact scalar accumulator from Milestone 1.
2. **`k6_counter_executor` (learned skill reuse):** Loads a frozen `counter_params[5] = [α, u+, u-, u0, β_stop]` artifact trained by K.6 World A (`src/phase_k6_core/counter.py`, read-only import; artifact SHA-256 and exact 5 floats recorded in the K.7 receipt). At each L1 step:
   - Maps L1's binary `succeeded` flag from `obs.disc` into K.6's discrete one-hot event interface: `EVT_INC` (`[1, 0, 0]`) if `succeeded == 1`, else `EVT_NULL` (`[0, 0, 1]`);
   - Updates `c = counter.advance(k6_counter_params, c, EVENTS[evt])`;
   - Stops the current clause when `counter.stop(k6_counter_params, c, target_n)` holds (`|β_stop * c - target_n| <= 0.45`), resets `c = 0.0` at clause boundaries, and emits `L1_DONE` after the final clause.
   - Verifies **`max |Δθ_cnt| = 0.0`** across all K.7 training and evaluation phases.

Before evaluating any language learner, `k6_counter_executor` with oracle `ctrl_goal` must pass **Stage 0b oracle validation (`1.000` on all 4 L1 strata)**.

---

## 5. Stage 2 Teaching Controls & Exact Protocols

All Stage 2 arms run on the exact same `36` T1 episodes and `4` L1 evaluation strata on gate seed `832` (and dev seeds `833–836` after `832` passes):

1. **`T1_trajectory` (Primary):** Unified EM trained strictly on `LearnerEpisodeFeedback(tokens, realized_event_trace, solved)` (`ctrl_goal` hidden).
2. **`T1_goal_spec` (Clause-Boundary Loss Control):** Unified EM trained with `ctrl_goal` supplied directly as $E$ (without losing clause boundaries on merged same-verb traces). Because `ctrl_goal` and `realized_event_trace` carry identical action/count information on all `32/36` unmerged L1 T1 episodes and differ only on the `4/36` merged same-verb episodes (`FWD 1 then FWD 2`, `FWD 2 then FWD 1`), results and parameter agreement are reported **separately for merged vs. unmerged T1 traces**.
3. **`enum_4dir_shared_lex` (Cheap Non-EM Comparator):** Enumerates all `4` direction pairs `(d_vc, d_seq) ∈ {0, 1}^2`, fits shared per-token `lex_logp` directly by aligned counting on `T1_trajectory` (uniform split on merged traces), and selects the highest T1 log-likelihood pair using T1 evidence alone. Isolates what iterative EM adds over 4-direction enumeration.
4. **`T1_no_scaffold` (Sparse-Feedback Exploration Control):** Runs the `36` T1 episodes with `goal_visible = 0` from episode `0`.
   - **Predefined deterministic exploration policy:** For each episode, determine candidate clause structure from `len(nonpad(tokens))` (`1` clause if `len == 2`, `2` clauses if `len == 5`), rank untried candidate goals under current `(theta_lex, theta_struct)` (deterministic canonical tie-break), execute **1 attempt per episode** (retry budget `= 1`, matching T1's `36`-episode exposure budget), mark failed goals as eliminated for that exact token tuple so they are never retried, and refit EM from solved episodes whenever a new solved episode is recorded.
   - **Mandatory accounting for every arm:** Report `total_attempts`, `solved_t1_labels`, `unique_solved_templates`, `merged_vs_unmerged_agreement`, and measured wall/CPU compute separately.

---

## 6. Frozen Stage 2 Pass Bars (`G-K7-1`) & Computation Measurement Plan

### 6.1 Pre-Committed Pass Bars (Gate Seed `832`)

| Gate | Requirement |
|---|---|
| **`G-K7-1a` (K.6 Skill Reuse)** | `k6_counter_executor` with oracle `ctrl_goal` scores `1.000` on all `4` L1 strata (`grounding`, `minimal_pairs` both-correct, `heldout_verb_count`, `cross_context_holdout`) with `max |Δθ_cnt| = 0.0`. |
| **`G-K7-1b` (Primary Comprehension)** | `T1_trajectory` driving frozen `k6_counter_executor` achieves `1.000` on `grounding` (`12/12`), `1.000` both-correct on `minimal_pairs` (`8/8`), `1.000` on `heldout_verb_count` (`6/6`), and `1.000` on `cross_context_holdout` (`8/8`)—beating `ordered_template_factored_l1` (`0.000` on `cross_context_holdout`, `0.375` on `minimal_pairs`). |
| **`G-K7-1c` (Persistence & Audit)** | Static language-independence audit reports `0` violations on `src/phase_k7_core/`; `K701` checkpoint `< 64 KiB` round-trips with identical SHA-256 and `max |Δθ| = 0.0`; `max |Δθ_cnt| = 0.0` throughout. |

### 6.2 Theoretical Complexity & Measurement Plan (Per [computation-reporting.md](computation-reporting.md))

Let $N = 36$, $I_{\text{EM}} = 15$, $V \le 64$, $A \le 6$, $C \le 8$, $M = 25$, $L \le 8$:
- **Persistent storage:** `17,680 B` (`K701` fixed-rank `int64`/`float64`).
- **Initialization & normalization cost:** $O(N \cdot L \cdot M + V \cdot M)$ scalar operations (co-occurrence accumulation + per-row log-normalization).
- **EM fit cost:** $O\bigl(I_{\text{EM}} \cdot (N \cdot (2 + 4 C) + V \cdot M)\bigr)$ scalar operations (E-step alignments + M-step accumulation + per-row log-normalization).
- **`enum_4dir_shared_lex` selection cost:** $O(4 \cdot (N \cdot C + V \cdot M))$ scalar operations.
- **Inference (`parse_tokens`) cost:** $O(2 A C)$ (1-clause) or $O(4 (A C)^2)$ factored to $O(4 A C)$ per clause span (2-clause, since left and right spans decouple given $(d_{\text{vc}}, d_{\text{seq}})$!).

**Measured runtime protocol (no unmeasured timing claims):**
- Every run executes through [k7_cost_ledger.py](../experiments/k7_cost_ledger.py) (`workers=1`, `threads=1`, `OPENBLAS_NUM_THREADS=1`), writing deterministic scientific JSON separately from `-runtime.json`.
- Named timing phases recorded separately in `-runtime.json`: `k6_counter_prep`, `stage0b_k6_oracle`, `t1_trajectory_init`, `t1_trajectory_em_fit`, `t1_trajectory_eval`, `t1_goal_spec_fit_eval`, `enum_4dir_selection_eval`, `t1_no_scaffold_explore_eval`, and `parse_latency_bench` (explicitly reporting warmup count, repeat count `R = 200`, median, and IQR/spread).
