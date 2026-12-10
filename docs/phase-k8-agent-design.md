# Phase K.8 Milestone 1 — Stage 2 Agent Design (`src/phase_k8_core/`)

**Date:** 2026-12-10
**Frozen Contract:** [phase-k8-r1-world-gate-contract.md](phase-k8-r1-world-gate-contract.md)
**Stage 0/1 Baseline Reference:** [phase-k8-r1-baseline-report.md](phase-k8-r1-baseline-report.md) (`14/14` gates passed on `843`)

---

## 1. Core Design Goals & Strict Language Independence

`src/phase_k8_core/` is a strictly language-independent numeric core (`0` violations under `verify_language_independence`, raw binary `K801` checkpoint `< 32 KiB`) with zero strings, zero host-language AST objects, and zero simulator internals. It answers the two Stage 2 Milestone 1 questions:
1. Can an audited, compact numeric core (`K801`) reproduce the Stage 1 `two_entry_table_tree` benchmark across all five R1 strata (`r1_grounding`, `r1_numeral_transfer`, `r1_length_and_shape_extrap`, `r1_nested_precedence_pairs`, `r1_parse_ambiguity`) with `max |Δθ_cnt| = 0.0`, `0` diffs under bijective lemma-ID renaming, and `0` diffs under `obs_acts` row permutation?
2. How does pure curriculum ordering (`feedback_ordered` vs. `feedback_shuffled` vs. `feedback_reversed`) affect feedback-only learning (`goal_visible = 0`) at **both** final accuracy and **frozen matched cumulative interaction-cost checkpoints** under identical proposal, update, and retry rules?

---

## 2. Numeric State & `K801` Persistence (`< 32 KiB`)

All persistent state is stored as fixed-shape numeric arrays packed with magic `b'K801'` (wrapping `src.phase_k4_core.persist`, hard cap `32 KiB`):

| Array | Shape & Dtype | Bytes | Semantics |
|---|---|---:|---|
| `k6_counter_params` | `(5,) float64` | `40` | Frozen K.6 World A counter (`seed = 821`, never updated; `max \|Δθ_cnt\| = 0.0`) |
| `vocab_ids` | `(32,) int64` | `256` | Registered opaque lemma IDs (`0` = empty) |
| `action_ids` | `(8,) int64` | `64` | Registered opaque non-`DONE` action IDs (stored sorted $\implies$ `obs_acts` row-order invariant) |
| `pred_logp` | `(32, 8) float64` | `2,048` | Normalized log-probability of `pred_lemma_id -> action_slot` |
| `num_logp` | `(32, 3) float64` | `768` | Normalized log-probability of `num_lemma_id -> count ∈ {1, 2, 3}` |
| `conn_logp` | `(32, 2) float64` | `512` | Normalized log-probability of `rel_lemma_id -> {SEQ_FWD, SEQ_REV}` |
| `cal_local_codes` | `(32,) int64` | `256` | Opaque `local_code` keys observed during kinematic calibration |
| `cal_p_exec` | `(32, 8) int8` | `256` | Calibrated 1-step affordance (`-1` unknown, `0` blocked, `1` succeeds) |
| `cal_t_next` | `(32, 8) int64` | `2,048` | Calibrated next `local_code` after executing action slot |
| `refuted_k1` | `(32, 32, 8, 3) uint8` | `24,576` | *(Ephemeral training-only mask, NOT stored in `K801`)* |
| `flags` | `(8,) int64` | `64` | `[n_vocab, n_actions, n_cal_codes, n_updates, freeze_k6, 0, 0, 0]` |

**Persistent `K801` binary size:** **`~6.4 KiB`** (`<< 32 KiB` cap).

---

## 3. Unified Recursive Execution, Pre-Motion Disambiguation, and Proposal/Update Rules

### 3.1 Recursive Binary Tree Execution & Ambiguity Commitment
- Given `NumericParseSlate` slot `k` (`alt_valid[k] == 1`), `decode_slot` traverses the rooted binary tree from `root_node_id[k]` using integer array indexing over `discourse_edges[k]`, `frames[k]`, and `mentions[k]`.
- Each leaf resolves `(argmax_a pred_logp[p_idx, a], argmax_c num_logp[n_idx, c] + 1)`; each internal edge resolves `argmax_d conn_logp[r_idx, d]` (`0 = left-then-right`, `1 = right-then-left`).
- When `alt_valid[1] == 1`, `choose_alt_and_decode` simulates each candidate's decoded prefix through `(cal_local_codes, cal_p_exec, cal_t_next)` starting from `obs_disc[1, 2]` (`local_code_0`) and commits to `chosen_alt ∈ {0, 1}` **before any action is emitted**.
- `K8ClauseExecutor` executes the committed clause list using the frozen K.6 counter, reading `done_act` from `obs_acts[obs_acts[:, 2] == 1, 0]` and `no_exec_code` directly from reset `obs_disc[0, 2]`.

### 3.2 Unified Feedback-Only Proposal & Update Rules (Identical Across All Three Curricula)
All three curricula (`feedback_ordered`, `feedback_shuffled`, `feedback_reversed`) share the **exact same** `propose_attempt` and `observe_outcome` methods on `K8LanguageCore` (with `R_max = 12` retries per episode):

1. **Concrete proposal generation (`propose_attempt`):**
   - **On `k = 1` (`1` leaf `(p_idx, n_idx)`):** Scores all `(a, c)` in `0..n_actions-1 × 0..2` by `pred_logp[p_idx, a] + num_logp[n_idx, c]` (excluding `(p_idx, n_idx, a, c)` already marked in `refuted_k1` and proposals already in the episode's `tried_seqs`), and returns the highest-scoring concrete proposal `[[action_ids[a], c + 1]]`.
   - **On `k = 2` (`2` leaves `(p0, n0)`, `(p1, n1)` and connective `r_idx` — including when BOTH leaves are completely unbound!):**
     - Collects the top-ranked candidate `(a, c)` pairs for each leaf (respecting `refuted_k1` and preferring `a0 != a1` when `p0 != p1`), scores joint tuples `(a0, c0, a1, c1, d)` by the exact unified model log-score:
       $$\text{score}(a_0, c_0, a_1, c_1, d) = \log P(a_0 \mid p_0) + \log P(c_0 \mid n_0) + \log P(a_1 \mid p_1) + \log P(c_1 \mid n_1) + \log P(d \mid r),$$
       skips any tuple whose expanded clause sequence is already in the episode's `tried_seqs`, and returns the highest-scoring **concrete 2-clause proposal**.
     - Therefore, starting with two completely unbound leaves on a `k = 2` episode ALWAYS emits a concrete non-empty proposal on `attempt 0`, and every failed terminal bit (`solved == 0`) strictly advances the search to a distinct concrete proposal on retry.
2. **Terminal-bit posterior update (`observe_outcome`):**
   - **If `solved == 1`:** Reinforces the winning `(p_idx -> a)`, `(n_idx -> c)`, and (if `k = 2`) `(r_idx -> d)` log-odds by `ETA_POS = 6.0`, applies symmetric mutual-exclusivity inhibition (`-ETA_COMP = -3.0`) to competing lemmas for the same action/count/direction, and re-normalizes each row via log-softmax.
   - **If `solved == 0`:** Appends the executed clause sequence to the episode's `tried_seqs`; if `k = 1`, marks `refuted_k1[p_idx, n_idx, a, c] = 1` and applies a mild negative update (`-ETA_NEG = -0.75`); if `k = 2` and both leaves already have confident posteriors (`max P > 0.90`), applies `-ETA_NEG` to `conn_logp[r_idx, d]`.

---

## 4. Frozen Matched-Cost Checkpoints for Curriculum Ablation

Before running the curriculum comparison on gate seed `843`, we freeze the **matched cumulative interaction-cost checkpoints** (measured in cumulative `T1` episode attempts, with `0` evaluation updates and `0` evaluation retries at every checkpoint):

- **Frozen attempt-budget checkpoints:** `C ∈ {16, 32, 48, 64, 96, 128, 192, 256, FINAL}` cumulative `T1` attempts (recorded when a curriculum reaches or crosses `C` attempts, or at its final state if it finishes all `48` `T1` episodes in `< C` attempts).
- **Metrics recorded at every checkpoint & final state:**
  - All 5 held-out strata (`r1_grounding /24`, `r1_numeral_transfer /9`, `r1_length_and_shape_extrap /48`, `r1_nested_precedence_pairs /16`, `r1_parse_ambiguity /16` + `/32` first-choice),
  - Cumulative attempts, retries, environment steps, solved training episodes, and posterior updates (`n_updates`).

---

## 5. Theoretical Time & Storage Complexity

- **Core memory & `K801` checkpoint:** $O(V_{\max} A_{\max} + L_{\text{cap}} A_{\max}) \approx 6.4\text{ KiB}$ persistent (`< 32 KiB`).
- **Tree decoding & ambiguity check:** $O(F + E)$ time, $O(E)$ stack space per candidate (`K_ALT <= 2`).
- **`T1` proposal ranking:** $O(A_{\max} C_{\max})$ per `k = 1` attempt (`<= 24` candidates); $O((A_{\max} C_{\max})^2 \cdot 2)$ worst-case per `k = 2` attempt (bounded by top-$B$ leaf beam $B = 15 \implies <= 450$ joint tuples, `< 0.2 ms` in numpy).
- **Curriculum ablation total work:** $3 \times 48 \times (1 + 12) \le 1,872$ training attempts worst-case + $3 \times 9 \times 145$ frozen evaluation episodes (`< 3 s` total on CPU).
