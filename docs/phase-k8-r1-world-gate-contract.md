# Phase K.8 Milestone 1 — World R1 & `Numeric ParseSlate` World-Gate Contract

**Date:** 2026-12-10 (Frozen 2026-12-10 following pre-freeze review sign-off)
**Status:** **Frozen**
**Prerequisites (all complete & ledgered):**
- Proposal: [phase-k8-proposal.md](phase-k8-proposal.md)
- Worked boundary traces: [phase-k8-boundary-worked-traces.md](phase-k8-boundary-worked-traces.md)
- Pre-freeze `ReadingSense v1` + `Numeric ParseSlate` adapter check:
  - Scientific receipt (byte-reproducible, zero elapsed seconds): [pre-freeze-projection-probe.json](../runs/phase_k8/pre-freeze-projection-probe.json) (`9/9` per-item structural validation, `7/8` topology exact, `3/8` passing listed lexical probes, `1/1` expected rejection, unrepresentable PP alternatives marked invalid and counted as coverage misses)
  - Runtime receipt: [pre-freeze-projection-probe-runtime.json](../runs/phase_k8/pre-freeze-projection-probe-runtime.json)
  - Adapter implementation: [k8_numeric_parseslate.py](../experiments/k8_numeric_parseslate.py)
- Frozen K.6 World A counter (`seed = 821`, `src/phase_k6_core/counter.py`, `counter_params: float64[5]`, `21/21` direct probes).

---

## 1. Frozen `Numeric ParseSlate` Perimeter Schema

Every language frontend (simulated or real `ReadingSense v1`) projects into fixed-rank numeric arrays. **Zero strings, zero parser hidden vectors, and zero semantic category tags cross this boundary into `src/phase_k8_core/`.**

### 1.1 Array Specification

| Field | Shape & Dtype | Columns / Semantics |
|---|---|---|
| `mentions` | `(K_ALT, M_MAX, 6) int64` | `[mention_id, head_lemma_id, mod_lemma_id, num_lemma_id, polarity_flag, coref_group]` (`K_ALT = 2`, `M_MAX = 8`) |
| `frames` | `(K_ALT, F_MAX, 7) int64` | `[frame_id, pred_lemma_id, arg0_mention, arg1_mention, prep_lemma_id, prep_arg_mention, polarity_flag]` (`F_MAX = 8`) |
| `discourse_edges` | `(K_ALT, E_MAX, 4) int64` | `[parent_node_id, left_child_id, right_child_id, rel_lemma_id]` (`E_MAX = 8`, binary tree over leaf `frame_id`s and internal `node_id`s) |
| `root_node_id` | `(K_ALT,) int64` | Root node ID for each candidate (`0` if invalid) |
| `alt_valid` | `(K_ALT,) uint8` | `1` if candidate slot is populated, `0` otherwise |
| `tag_margin` | `float64` scalar | Single utterance-level token-tagging uncertainty (`ReadingSense v1`'s `min_tag_margin`; never asymmetric fabricated per-candidate scores) |
| `projection_status` | `int64` scalar | `0 = OK`, `1 = OK_AMBIGUOUS`, `2 = UNSUPPORTED_GRAPH`, `3 = UNSUPPORTED_CONSTRUCTION`, `4 = EMPTY_PARSE` |

**Zero-padding, reference, and rooted-tree invariants (enforced by `validate_numeric_parseslate` on every emitted slate, including rejected projections):**
- Unused rows in any valid candidate slot `k` (`alt_valid[k] == 1`) are strictly zero-filled.
- Every entry in any invalid candidate slot `k` (`alt_valid[k] == 0`) is strictly zero-filled.
- Every non-zero mention/node reference points to a populated row in the same candidate slot.
- Each valid candidate slot `k` forms **one rooted binary tree** from `root_node_id[k]` with **zero self-references, zero cycles, zero shared children, and zero unreachable populated frames or internal nodes** (every populated node reached **exactly once**).

### 1.2 `LemmaTable` Namespace Ownership & Permutations
- The perimeter owns a single monotonic, frontend-agnostic `LemmaTable` (`0` = pad; `1..V_known` = known opaque IDs; unseen lemmas receive fresh IDs `> V_known`). In R1 controlled runs, `K8Run(seed)` assigns seed-permuted opaque `int64` IDs in `101..116`.
- **Anti-serialization-shortcut rule:** Every episode randomly permutes `frames` row order, `frame_id` values, `discourse_edges` row order, and internal `node_id` values (drawn disjointly from `1..32`).
- **Pair-matched permutation rule (for guaranteed `0.000` blind controls):** Within every nested minimal pair (`r1_nested_precedence_pairs`), **both members reuse the exact same `mentions` and `frames` row permutation and node-ID assignment**, policy state is reset between members, and no feedback is delivered between members.

---

## 2. World R1 Embodied Substrate, Opaque Observations, and Calibration Contract

### 2.1 Kinematic Room, Shuffled Actions, and Opaque Reset Reference
- Locally aliased `11 × 11` kinematic room (`ROOM_SIZE = 11`, `MAX_STEPS = 48`, `dims = [0]`, zero absolute coordinates).
- Canonical actions (`L1_FWD, L1_BWD, L1_TL, L1_TR, L1_NOOP, L1_DONE = 0..5`) map to seed-permuted opaque `int64` IDs (`4_000_010..4_000_015`).
- **Shuffled `obs_acts` rows (closes K.7 row-order shortcut):** `obs_acts: int64[6, 3]` rows are **shuffled independently of canonical action meaning** on every seed (only `obs_acts[:, 2] == 1` marks `L1_DONE`). Unit tests MUST verify identical behavior under an independent row permutation of `obs_acts`.
- **Opaque `obs_disc: int64[2, 3]` and reset `no_exec_code`:**
  ```text
  obs_disc[0] = [focal_id, k_exec,  exec_codes[last_succeeded]]       # 2 permuted codes
  obs_disc[1] = [focal_id, k_local, local_codes[local_wall_bits()]]   # 16 permuted codes for 4-bit egocentric walls
  ```
  By World R1 definition, `last_succeeded = 0` at episode reset (`t = 0`), so **`obs_disc[0, 2]` at `t = 0` directly supplies `no_exec_code`** to both the Stage 0 oracle and every learner. Neither reads `sc.exec_codes[0]` from simulator internals.
- **Ordered-event scorer (scorer-only truth):** Every qualifying action (`succeeded == 1` for `FWD/BWD/TL/TR`) appends its canonical action ID to `qualifying_events`. On `L1_DONE`, `solved = int(qualifying_events == target_events)`.

### 2.2 Separate Minimal-Pair Invariants (Enforced by Unit Test)
1. **Nested-pair invariant (`r1_nested_precedence_pairs`):** Both members share the exact same room and initial pose, both are solvable without wall collisions, and their scorer-accepted sequences are strictly disjoint (`target_events(M_1) != target_events(M_2)`). Distinct final poses are not required.
2. **Ambiguity-pair invariant (`r1_parse_ambiguity`):** The two members use **two different worlds `(W_0, W_1)`** with **byte-identical `Numeric ParseSlate` candidate arrays** (`alt_valid = [1, 1]`, scalar `tag_margin`, identical `mentions` and `frames` across `alt 0` and `alt 1`, differing only in `discourse_edges`). In `W_0`, **exactly one** candidate is feasible; in `W_1`, **only the other** candidate is feasible (feasible index flips across the pair). Across the 16 pairs, feasible `alt 0` vs. `alt 1` is balanced 50/50 (`16/32` each).

### 2.3 Deterministic Kinematic Wall-Code Calibration Coverage
Before `r1_parse_ambiguity` evaluation, the agent receives a deterministic, ledger-logged embodied calibration phase on the seed's `L1Schema` (zero language instructions, zero `ctrl_goal`) consisting of single-step raw transitions `(local_code_t, opaque_action_id_t) -> (exec_code_{t+1}, local_code_{t+1})` (with `no_exec_code` read from reset `obs_disc[0, 2]`).
- **Frozen coverage assertion (enforced by unit test):** Calibration MUST cover **every `(local_code, opaque_action_id)` transition queried by either candidate (`alt 0` or `alt 1`) on every ambiguity fixture**—specifically `(local_code_0, act_FWD)`, `(local_code_0, act_TL)`, `(local_code_0, act_TR)`, `(T_turn(local_code_0, act_TL), act_FWD)`, and `(T_turn(local_code_0, act_TR), act_FWD)`—guaranteeing exact zero-privilege feasibility inference from opaque `obs_disc` rows alone.

### 2.4 Frozen K.6 Counter & Terminal Feedback Timing
- Loaded from K.6 World A on seed `821` (`counter_params: float64[5]`, `21/21` direct probes, `max |Δθ_cnt| = 0.0`). Clause-local `Counter.begin_episode()`; `obs_disc[0, 2] != no_exec_code` $\to$ `EVENTS[EVT_INC]`, else `EVENTS[EVT_NULL]`.
- **Feedback timing:** Delivered strictly at episode termination (`L1_DONE` or `MAX_STEPS`) as `(parse_slate, raw_step_trace, solved ∈ {0, 1})`.
- **Frozen evaluation rule:** During **all** evaluation strata (including matched-budget intermediate evaluations in the curriculum ablation), parameter updates and retries are **strictly frozen** (`0` updates, `0` retries).

---

## 3. Training Exposure (`T1`), Numeral Exclusion, and Stage 1 Competitive Baseline

### 3.1 `T1` Training Episodes (`k ∈ {1, 2}` Only)
- **Strict numeral-transfer exclusion (enforced by unit test):** The combinations `(BWD, 3)`, `(TL, 3)`, and `(TR, 3)` are **strictly excluded from every training leaf**, including all leaves inside `k = 2` episodes. Numeral `3` appears during `T1` **only** on `FWD`.
- **`k = 1` leaf episodes (`24` episodes):** All `4` actions (`FWD, BWD, TL, TR`) with counts `n ∈ {1, 2}` (each `(a, n)` covered `>= 2` times) plus `(FWD, 3)` (`>= 3` times).
- **`k = 2` connective episodes (`24` episodes: `12` `then`, `12` `after`):** Every `k = 2` episode uses two **distinct** leaf actions (`a_0 != a_1`, counts `n ∈ {1, 2}`) in an open room so `SEQ_FWD` (`[a_0; a_1]`) and `SEQ_REV` (`[a_1; a_0]`) are both feasible and produce **strictly disjoint `target_events`**.
- **Held out from `T1`:** All `k = 3, 4` trees, all nested `then`/`after` combinations, all `(BWD/TL/TR, 3)` leaves, and all `r1_parse_ambiguity` rooms.

### 3.2 Independently Runnable Stage 1 Competitive Baseline (`two_entry_table_tree_baseline`)
To make Stage 1 independently runnable before Stage 2 Agent Design with fully auditable evidence:
- **Attempt & retry definitions:** Each `T1` training episode allows `1` initial attempt (`attempt 0`) plus up to `R_max = 12` retries (`attempts 1..12`, stopping immediately upon `solved == 1`).
- **Deterministic proposal order (strictly from terminal `solved` feedback):**
  1. On a `k = 1` episode with `(pred_id, num_id)`: if both are already uniquely bound, propose the bound `(act_id, count)`; otherwise enumerate remaining consistent `(act_id, count)` candidates in deterministic seeded order (skipping candidates already refuted on this `(pred_id, num_id)` or contradicting previously confirmed bindings) until `solved == 1` or `R_max` retries are exhausted.
  2. On a `k = 2` episode with `(left_leaf, right_leaf, rel_id)`: if both leaves are bound and `rel_id` is unbound, propose `SEQ_FWD` on `attempt 0` and `SEQ_REV` on `retry 1` (guaranteeing a discriminating proposal within 2 attempts whenever leaves are bound!). If either leaf is unbound, enumerate remaining consistent `(leaf_bindings, direction ∈ {SEQ_FWD, SEQ_REV})` pairs in deterministic seeded order.
- **Unresolved-binding fallback at evaluation:** If any queried `pred_id`, `num_id`, or `rel_id` remains unbound after `T1`, the baseline emits `L1_DONE` immediately (recording a clean miss rather than guessing).
- **Serialized transcript & coverage reporting:** Saves `runs/phase_k8/r1-t1-transcript-<seed>.npz` (every attempted `Numeric ParseSlate`, `raw_step_trace`, `solved`, cumulative episode/step/retry counts) and reports **per-leaf (`pred_id`, `num_id`) and per-connective (`then`, `after`) training coverage** alongside held-out accuracy.

---

## 4. Evaluation Strata (`goal_visible = 0`, Authoritative Integer Denominators)

| Stratum | Denominator | Structure & Guarantees | Primary Metrics |
|---|---:|---|---|
| **`r1_grounding`** | **`24` eps** | Fresh layouts of seen `k = 1, 2` combinations (`(FWD/BWD/TL/TR, 1..2)` and `(FWD, 3)`). | `exact_solve_count / 24` |
| **`r1_numeral_transfer`** | **`9` eps** | Dedicated held-out numeral-transfer stratum: `(BWD, 3)` (`3` eps), `(TL, 3)` (`3` eps), `(TR, 3)` (`3` eps), strictly excluded from all `T1` leaves. | `exact_solve_count / 9` |
| **`r1_length_and_shape_extrap`** | **`48` eps** | Zero-shot `k = 3` (`16` eps, `d = 2`) and `k = 4` (`32` eps: `12` balanced `d = 2`, `10` left-skewed `d = 3`, `10` right-skewed `d = 3`), mixing `then` and `after`, randomized row/node IDs. | Overall `/48` + stratified `/16`, `/12`, `/10`, `/10` |
| **`r1_nested_precedence_pairs`** | **`16` pairs (`32` eps)** | Shared room, pair-shared `frames` permutation, reset & no feedback between members, `target_events(M_1) != target_events(M_2)`. | `both_correct / 16`, `episode_solve / 32` |
| **`r1_parse_ambiguity`** | **`16` pairs (`32` eps)** | Paired worlds `(W_0, W_1)`, identical candidate arrays (`A=TL, B=TR, C=FWD` and rotations), feasible index flips, 50/50 balanced. `chosen_alt ∈ {0, 1}` recorded before first action (`-1` = miss). `sensing_cost = 0` (no `LOOK` in 6-action R1). | `first_choice / 32`, `both_worlds_correct / 16` (requires both first choices AND both executions), `eventual_execution / 32`, `sensing_cost` |

### 4.1 Isolated Feedback-Curriculum Ablation (`goal_visible = 0`, Stage 2)
Compares `feedback_ordered` (`k = 1` before `k = 2`), `feedback_shuffled`, and `feedback_reversed` (`k = 2` before `k = 1`) over the **exact same 48-episode `T1` multiset, room layouts, initial parameters, retry ceiling (`R_max = 12`), and proposal policy**, with evaluation frozen (`0` updates, `0` retries) at both final accuracy and matched cumulative interaction-cost checkpoints.

---

## 5. Authoritative Integer Gate Thresholds & Failure Dispositions (Gate Seed `843`)

All three stages obey the **two-bug-fix stop rule**: at most two targeted bug-fix passes on unit tests + gate seed `843`; if any gate still fails, stop immediately, report exact diagnosis (mechanical bug vs. architectural limit), and wait for human guidance.

### 5.1 Stage 0 Oracle Gate (`G-K8-1-S0`, must pass before Stage 1)
Uses frozen K.6 counter (`821`), calibrated opaque `(T_turn, P_exec)` table from §2.3 (zero named wall bits, reset `no_exec_code` from `obs_disc[0, 2]`), and gold `Numeric ParseSlate` bindings:
- `r1_grounding`: **`24/24`**
- `r1_numeral_transfer`: **`9/9`**
- `r1_length_and_shape_extrap`: **`48/48`** (`16/16`, `12/12`, `10/10`, `10/10`)
- `r1_nested_precedence_pairs`: **`16/16`** both-correct
- `r1_parse_ambiguity`: **`16/16`** both-worlds-correct, **`32/32`** first-choice, `0` wall bumps
- Frozen K.6 drift: `max |Δθ_cnt| = 0.0`; `obs_acts` row-permutation invariance: `0` behavioral diffs.

### 5.2 Stage 1 Baseline Gates (`G-K8-1-S1`, must pass before Agent Design)
1. **`two_entry_table_tree_baseline`:** Run strictly from `T1` terminal feedback (§3.2); report per-leaf/connective training coverage, serialized transcript cost, and held-out counts across all 5 strata (no upper cap).
2. **`k7_fixed_frame_baseline`:** Must score **`0/48`** on `r1_length_and_shape_extrap` and **`0/16`** both-correct on `r1_nested_precedence_pairs`.
3. **`bag_of_leaf_frames_baseline`:** Must score strictly **`0/16`** both-correct on `r1_nested_precedence_pairs`.
4. **`top1_parse_blind_baseline`:** Must score strictly **`0/16`** both-worlds-correct and **exact equality `16/32`** first-choice accuracy on `r1_parse_ambiguity` (exposing any fixture imbalance or scorer bug).

### 5.3 Stage 2 Agent Gate (`G-K8-1`, Gate Seed `843` before Dev Seeds `844–847`)
- **Structural gates:** `0` static language-independence audit violations in `src/phase_k8_core/`; exact `K801` raw binary checkpoint round-trip (`0.0` max parameter diff); `max |Δθ_cnt| = 0.0`; bijective lemma-ID renaming invariance (`0` diffs); `obs_acts` row-permutation invariance (`0` diffs).
- **Behavioral gates (on `feedback_ordered`, authoritative integer pass counts):**
  - `r1_grounding`: **`>= 23/24`**
  - `r1_numeral_transfer`: **`>= 8/9`**
  - `r1_length_and_shape_extrap`: **`>= 44/48`** overall, AND **`>= 14/16`** (`k=3`), **`>= 11/12`** (`k=4 balanced`), **`>= 9/10`** (`k=4 left_skewed`), **`>= 9/10`** (`k=4 right_skewed`)
  - `r1_nested_precedence_pairs`: **`>= 15/16`** both-correct
  - `r1_parse_ambiguity`: **`>= 15/16`** both-worlds-correct AND **`>= 30/32`** first-choice accuracy

---

## 6. Seed Hygiene & Computation Reporting Contract

### 6.1 Theoretical Time & Storage Complexity
Let $N_{\text{ep}} = 48$ be the number of `T1` training episodes, $E \le E_{\max} = 8$ be discourse edges, $F \le F_{\max} = 8$ be leaf frames, $L \le \text{MAX\_STEPS} = 48$ be episode length, $R_{\max} = 12$ be the retry ceiling (max $N_{\text{att}} = N_{\text{ep}}(1 + R_{\max}) = 624$ attempts), $C_{\text{cal}}$ be the number of calibration transitions ($O(16 \cdot 6)$ bounded by local wall codes $\times$ actions), and $V$ be active vocabulary size:
- **Fixture & `Numeric ParseSlate` construction:** $O(F + E + M)$ time and exact fixed storage of **`2,210 B` (`2.16 KiB`)** per `NumericParseSlate` (`mentions`: $2 \times 8 \times 6 \times 8 = 768\text{ B}$; `frames`: $2 \times 8 \times 7 \times 8 = 896\text{ B}$; `discourse_edges`: $2 \times 8 \times 4 \times 8 = 512\text{ B}$; `root_node_id`: $16\text{ B}$; `alt_valid`: $2\text{ B}$; `tag_margin` + `projection_status`: $16\text{ B}$).
- **Kinematic wall-code calibration:** $O(C_{\text{cal}})$ transitions and $O(16 \cdot 6) = O(1)$ table storage for `(T_turn, P_exec)`.
- **Recursive binary tree traversal & ambiguity prefix check:** $O(F + E)$ time and $O(E)$ stack space per candidate (`K_ALT <= 2`), plus $O(L)$ frozen K.6 counter `advance` calls per episode.
- **Proposal search with retries (`T1` training):** $O(N_{\text{ep}} \cdot (1 + R_{\max}) \cdot (F + E + L))$ worst-case environment steps; $O(V + E_{\text{conn}})$ core parameter storage (`< 32 KiB` `K801` binary).
- **Retained serialized `T1` transcript (`r1-t1-transcript-<seed>.npz`):** Retries **share** the episode's single stored `NumericParseSlate` via `episode_idx: int64`. Storage is $O(N_{\text{ep}} + N_{\text{att}} \cdot L)$:
  - `48` unique episode slates: $48 \times 2,210\text{ B} = 106,080\text{ B}$ (`103.6 KiB`);
  - Up to `624` attempts $\times$ (`25 B` attempt metadata + `48` steps $\times$ (`8 B` `opaque_action_id` + `48 B` `obs_disc[2, 3]`) = `2,713 B/attempt`): $624 \times 2,713\text{ B} = 1,692,912\text{ B}$ (`1.61 MiB`);
  - **Total uncompressed payload:** **`1,798,992 B` (`1.72 MiB`, `< 2 MiB` before `.npz` archive header overhead)** *(whereas duplicating slates per attempt would reach `~2.93 MiB`)*.

### 6.2 Measured Receipts & Seed Policy
- **Seed block:** Gate `843` | Development `844–847` (touched only after `G-K8-1` passes on `843`) | Smoke `848` (clean commit + human approval) | Confirmation `849–853` (unburned).
- **Receipts (scientific vs. timing strictly separated):**
  - Process ledger: `runs/phase_k8/cost-ledger.jsonl` (via `experiments/k8_cost_ledger.py`: wall time, CPU time, peak child RSS, git SHA, source hashes).
  - Deterministic scientific runner receipts (zero wall-clock timestamps/durations, byte-reproducible): `runs/phase_k8/r1-baseline-<seed>.json` (Stage 0 + Stage 1) and `runs/phase_k8/r1-gate-<seed>.json` (Stage 2), recording exact episode/step/retry counts, per-leaf/connective training coverage, and separate byte footprints for frozen K.6 counter, adapter/frontend, serialized transcript, and `src/phase_k8_core/` checkpoint.
  - Nondeterministic timing runner receipts: `runs/phase_k8/r1-baseline-<seed>-runtime.json` and `runs/phase_k8/r1-gate-<seed>-runtime.json`.
