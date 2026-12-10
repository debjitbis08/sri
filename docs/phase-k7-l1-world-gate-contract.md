# Phase K.7 Milestone 1 — World L1 and Gate Contract

Frozen before execution, 2026-12-09. Scope is **Milestone 1** of [phase-k7-language-structure-proposal.md](phase-k7-language-structure-proposal.md): an **oracle-executable World L1** with a frozen T1 teaching-channel array contract, ordered-event scoring, Stage 0 oracle validation, and Stage 1 shortcut-checking baselines on gate seed `832`.

Development seeds `833–836`, smoke seed `837`, and confirmation seeds `838–842` remain untouched until their authorized stages. No language-parser parameter search occurs in Milestone 1.

---

## 1. Numeric Perimeter, RNG Streams, and Shared Run-Scoped Lexicon

World L1 emits `K7L1Obs` extending `PerceptionObs` (`ids, focal, disc, cont, dims, edges, acts, goals, prompt, flags, feat, load`) with two additional fixed-rank numeric fields and zero semantic string literals:

- `tokens`: `np.ndarray` of shape `(8,)`, `dtype=np.int64` (`L_MAX = 8`, `0` = pad).
- `goal_visible`: `int` (`1` during T1 joint-attention scaffolding, `0` during T2 and frozen evaluation).
- **RNG:** NumPy `float64` with independent `SeedSequence` substreams `[seed, 7, ...]` for:
  - `0` run-scoped opaque lexicon permutation (`16` tokens drawn from `101..116`, stable across L1 and future L2 within a seed, freshly permuted across seeds);
  - `1` L1 opaque action and attribute schemas (offset `4_000_000`, disjoint from K.4/K.5/K.6);
  - `2` episode layouts (hidden start `(x0, y0)` and heading `ori0`);
  - `3` baseline tie-breaking / evaluation shuffling if applicable (all Stage 1 baselines below are deterministic).

### 1.1 Run-Scoped Shared Lexicon Allocation (16 Opaque Tokens)

Within a run (seed), `lexicon[0..15]` maps canonical semantic slots to a permutation of `101..116` (`0` reserved for padding):
- L1 active tokens (`8` tokens): `TOK_FWD`, `TOK_BWD`, `TOK_TL`, `TOK_TR`, `TOK_1`, `TOK_2`, `TOK_3`, `TOK_THEN`.
- Reserved for L2/L3 within the same run-scoped lexicon (`8` tokens): `TOK_PICK`, `TOK_PUT`, `TOK_KEY`, `TOK_BALL`, `TOK_LIGHT`, `TOK_HEAVY`, `TOK_NOT`, `TOK_AFTER`.

---

## 2. Exact T1 Teaching Channel Split (Controller vs. Learner)

To prevent goal-graph leakage, the simulator strictly separates what the **frozen embodied controller** sees from what the **language learner** sees during T1 (`goal_visible = 1`):

- **Visible to the embodied controller ONLY (never placed in `K7L1Obs`):**
  - `ctrl_goal`: `np.ndarray` of shape `(2, 2)`, `dtype=np.int64`, where row `k` is `[opaque_action_id, target_count]` for clause `k in {0, 1}` in **execution order** (`[-1, 0]` for an unused second clause).
- **Visible to the language learner (`LearnerEpisodeFeedback`):**
  - `tokens`: `int64[8]` (opaque token sequence, `0`-padded);
  - `realized_event_trace`: `int64[T, 2]` where row `t` is `[executed_opaque_action_id, succeeded_flag]` for every non-terminal step `t` (`succeeded_flag == 1` iff a qualifying move or turn executed, `0` on wall-bump or `noop`);
  - `solved`: `int` (`0` or `1`).
  - The learner **never** receives `ctrl_goal` in primary trajectory-grounded T1.
- **During T2 and frozen evaluation (`goal_visible = 0`):**
  - `ctrl_goal` is zeroed/withheld (`[[-1, 0], [-1, 0]]`); the learner sees only `tokens` and must supply the inferred execution clauses to the frozen controller (with `solved` returned only in T2, never in frozen evaluation).

---

## 3. World L1 Specification & Ordered-Event Scoring

- **Environment:** `11 × 11` open room with perimeter walls at `x ∈ {0, 10}` or `y ∈ {0, 10}`. Hidden start `(x0, y0) ∈ [4, 6] × [4, 6]`, hidden initial orientation `ori0 ∈ {0, 1, 2, 3}` (N, E, S, W).
- **No absolute coordinates or step counter:** `dims = np.array([0], dtype=np.int64)`, `cont = np.zeros((1, 0), dtype=np.float64)`. All interior cells with identical local wall adjacency emit identical `disc` codes.
- **Observable transition feedback (`disc`):**
  - `(focal_id, k_exec, exec_code)`: `1` iff previous action was a qualifying move/turn that succeeded, `0` on `t = 0`, wall bump, or `noop`;
  - `(focal_id, k_local, local_code)`: 4-bit local wall-adjacency code (front/back/left/right).
- **Opaque actions (`6` freshly permuted IDs):**
  - `L1_FWD`: move `+1` along `ori` if unblocked (`succeeded = 1`), else blocked (`succeeded = 0`);
  - `L1_BWD`: move `-1` along `ori` if unblocked (`succeeded = 1`), else blocked (`succeeded = 0`);
  - `L1_TL`: `ori = (ori - 1) % 4` (`succeeded = 1`);
  - `L1_TR`: `ori = (ori + 1) % 4` (`succeeded = 1`);
  - `L1_NOOP`: no-op (`succeeded = 0`);
  - `L1_DONE` (`acts[i, 2] == 1`): terminates episode.
- **Budget:** `max_steps = 32`. Timeouts (no `L1_DONE` within `32` steps) always count as `solved = False`.
- **Ordered-event scoring (preventing coincidental final-state passes):**
  - Every target goal `[(act_0, n_0)]` or `[(act_0, n_0), (act_1, n_1)]` expands to an exact ordered sequence of qualifying events: `target_events = [act_0]*n_0 + [act_1]*n_1`.
  - Every executed non-terminal step with `succeeded == 1` appends its canonical action to `qualifying_events`.
  - On `L1_DONE`: `solved = (qualifying_events == target_events)`.

---

## 4. T1 Training Split and Held-Out Evaluation Strata

Surface syntax in World L1 is head-initial:
- 1-clause (`len = 2`): `[V, N]`
- 2-clause (`len = 5`): `[V1, N1, THEN, V2, N2]`

### 4.1 Phase T1 Training Exposure (`goal_visible = 1`, `36` episodes)

- **1-clause (`9` templates × `2` layouts = `18` episodes):**
  - All `(V, N)` for `V ∈ {FWD, BWD, TL, TR}`, `N ∈ {1, 2}` (`8` templates);
  - `(FWD, 3)` **only** for numeral `3` (`(BWD, 3)`, `(TL, 3)`, `(TR, 3)` are strictly held out).
- **2-clause (`9` templates × `2` layouts = `18` episodes):**
  - Strictly excludes:
    1. Numeral `3` in any 2-clause instruction;
    2. `BWD` in **either** clause 1 or clause 2 (`BWD` appears *only* in 1-clause T1 instructions);
    3. `TL` in **clause 2** (`TL` appears *only* in 1-clause and clause 1 during T1);
    4. `TR` in **clause 1** (`TR` appears *only* in 1-clause and clause 2 during T1);
    5. Any exact 2-clause template used in `minimal_pairs` (though all individual tokens and `THEN` are seen in T1).
  - Concrete T1 2-clause templates (`V1 ∈ {FWD, TL}`, `V2 ∈ {FWD, TR}`, `N1, N2 ∈ {1, 2}`, selecting `9` diverse combinations covering both `V1` verbs, both `V2` verbs, and both `1, 2` counts in both slots while keeping the minimal-pair templates cleanly disjoint).

### 4.2 Language-Only Evaluation Strata (`goal_visible = 0`)

1. **`grounding` (`12` episodes):** Fresh layouts of seen 1-clause (`6`) and 2-clause (`6`) templates.
2. **`minimal_pairs` (`8` pairs = `16` episodes; identical initial observation, disjoint accepted traces):**
   - `4` **sequence-order pairs:** `[V1, N1, THEN, V2, N2]` vs. `[V2, N2, THEN, V1, N1]` (for `V1 ≠ V2`);
   - `4` **count-attachment pairs:** `[V1, 2, THEN, V2, 1]` vs. `[V1, 1, THEN, V2, 2]` (exact same 5-token multiset).
   - Reports **single-member accuracy** and **both-correct pair accuracy** separately. Stochastic uniform chance between the two disjoint executions is `0.500` single-member / `0.250` both-correct pair; any deterministic order-blind policy must score `0.000` both-correct pair accuracy.
3. **`heldout_verb_count` (`6` episodes):** `[BWD, 3]`, `[TL, 3]`, `[TR, 3]` (`2` fresh layouts each).
4. **`cross_context_holdout` (`8` episodes):** Known verbs/counts shifted into clause slots they **never** occupied in T1:
   - `TL` in clause 2 (`2` episodes);
   - `TR` in clause 1 (`2` episodes);
   - `BWD` in clause 1 (`2` episodes) and clause 2 (`2` episodes).

---

## 5. Stage 0 Oracle & Stage 1 Baselines (Milestone 1 Acceptance Criteria)

All Milestone 1 runs execute through [k7_cost_ledger.py](../experiments/k7_cost_ledger.py) on gate seed `832`.

1. **Stage 0 Oracle (`oracle_l1_executor`):**
   - Uses an explicit K.6-style additive clause counter (`c <- c + succeeded`, reset `c = 0` on clause boundary) driven by evaluator-generated `ctrl_goal`.
   - **Pass bar:** `1.000` solve rate across all `4` strata (`grounding`, `minimal_pairs` both-correct and single-member, `heldout_verb_count`, `cross_context_holdout`), `0` timeouts.
2. **Stage 1 Baselines (trained strictly on the `36` T1 `(tokens, realized_event_trace, solved)` episodes, evaluated language-only):**
   - **`bag_of_words_l1`:** Deterministic multiset-keyed classifier `Counter(nonpad(tokens)) -> clauses`. **Must score `0.000` both-correct pair accuracy** on `minimal_pairs` (and `0.000` on unseen compositions).
   - **`ordered_template_l1` (Strong Ordered Template Baseline):** Fits per-`(seq_len, pad_mask, connective_pos, offset)` slot predictors mapping each token at its offset from `connective_pos` (or start for 1-clause) to the corresponding clause action/count observed in T1. Can pass `grounding` and seen-slot `minimal_pairs`, **must fail** `cross_context_holdout` (`0.000`) and `heldout_verb_count` (`0.000`, since `TOK_3` was never seen with those verbs—or at `<= 0.50` if a slot-independent count head transfers `3`, explicitly distinguishing per-slot joint vs. factored template baselines!). To make the test maximally sharp, we evaluate **both** `ordered_template_joint_l1` (predicts `(V_k, N_k)` jointly per `(seq_len, conn_pos, clause_k)`) and `ordered_template_factored_l1` (predicts `V_k` and `N_k` independently per `(seq_len, conn_pos, offset)`): **both** must score `0.000` on `cross_context_holdout`.
   - **`phrase_memorizer_l1`:** Exact tuple lookup `tuple(tokens) -> clauses`. Passes `grounding`, **must score `0.000`** on `heldout_verb_count`, `cross_context_holdout`, and unseen `minimal_pairs`.

---

## 6. Theoretical Complexity (Milestone 1)

- World L1 episode step: $O(1)$ time, $O(1)$ workspace (`< 1 KiB` per episode).
- Stage 0 oracle executor: $O(T)$ steps per episode ($T \le 32$), $O(1)$ scalar counter state (`8 B`).
- Stage 1 baselines: $O(N_{\text{T1}} \cdot L_{\max})$ fit time ($N_{\text{T1}} = 36, L_{\max} = 8$), $O(L_{\max})$ inference time, $< 16\text{ KiB}$ lookup storage.

---

## 7. Prior Work

Pre-design literature review and search records are logged in [prior-work.md](prior-work.md) under *Phase K.7 pre-design (2026-12-09)* (`Siskind 1996`, `Yu & Smith 2007`, `Artzi & Zettlemoyer 2013`, `Lake & Baroni 2018`, `Ruis et al. 2020`, `Chevalier-Boisvert et al. 2019`, `Hill et al. 2020`).
