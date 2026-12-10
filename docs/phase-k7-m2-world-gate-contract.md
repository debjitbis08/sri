# Phase K.7 Milestone 2 — Worlds L2 & L3 Contract (Stage 0 Oracle & Stage 1 Baselines)

Frozen before execution, 2026-12-10. Scope is **Milestone 2** of [phase-k7-language-structure-proposal.md](phase-k7-language-structure-proposal.md):
- **World L2:** Grounded object roles, modifiers, scope-local unary negation (`not`), and counted manipulation (`pick`/`put`) over the K.5 visual/tactile + K.6 replenished opaque-box substrate;
- **World L3a:** Shared-lexicon flipped-order grammar (`[N, V]` and `SEQ_REV` clause order using the exact L1 lexicon);
- **World L3b:** Counterbalanced 1–2 shot fast-mapping across all `4` familiar L1 actions with zero-shot pre-update control and familiar-word retention.

All Milestone 2 validation runs execute on gate seed `832` through [k7_cost_ledger.py](../experiments/k7_cost_ledger.py). Development seeds `833–836`, smoke seed `837`, and confirmation seeds `838–842` remain unburned.

---

## 1. World L2 — Object Roles, Modifiers, True Negation, and Counted Manipulation

### 1.1 Embodied Substrate, Positive Control & Permissibility Contract

- **Room:** `9 × 9` room (walls at `0` and `8`), agent start `(2, 4)` facing East (`ori = 1`), opaque box at `(4, 4)` (constant opaque state regardless of deposit count).
- **Candidate objects (all `4` `(shape × load)` types present simultaneously):**
  - Four candidate cells `(1, 2), (3, 2), (1, 6), (3, 6)` hold rotated classes:
    - `0 = LIGHT_KEY` (K.5 shape prototype `0`, mass `1.0 ± 0.05`)
    - `1 = HEAVY_KEY` (K.5 shape prototype `0`, mass `4.0 ± 0.05`)
    - `2 = LIGHT_BALL` (K.5 shape prototype `1`, mass `1.0 ± 0.05`)
    - `3 = HEAVY_BALL` (K.5 shape prototype `1`, mass `4.0 ± 0.05`)
  - 32D visual features use K.5's semi-orthogonal projection `W` (`32 × 10`), colour palette, per-world visual shift `b_world` (SD `0.12`), and step-keyed view noise (SD `0.02`). Tactile `load` is emitted **only while carrying** (`load = []` when empty-handed).
- **Out-of-view replenishment:** Depositing a matching item into the opaque box (`L2_TOG` facing box while carrying a valid target) increments `hidden_box_count += 1`, empties `carry`, and immediately spawns a fresh item of that `(shape, load)` at its vacated slot (keeping visible item count strictly `4`).
- **Permissibility contract:**
  - *Permitted intermediate actions:* Navigation (`TL, TR, FWD, BWD`), picking up a candidate (`L2_PICK`) to feel its tactile `load`, and dropping a non-matching candidate on an empty floor cell (`L2_DROP`).
  - *Disallowed / expensive errors:* Attempting `L2_TOG` at the box while carrying a non-matching item is **rejected** (`carry` remains occupied, `hidden_box_count` unchanged, `expensive_errors += 1`).
  - *Completion on `L2_DONE` (`max_steps = 160`, timeouts fail):*
    - `pick` goal: `solved = (carry matches (req_shape, req_load)) and (expensive_errors == 0)`.
    - `put` goal (`target_n`): `solved = (hidden_box_count == target_n) and (carry == -1) and (expensive_errors == 0)`.
- **Stage 0 Oracle Positive Control (`oracle_l2_executor`):**
  - Uses a frozen 32D linear shape classifier trained on K.5 familiar-room prototypes (`key` vs. `ball`, tested across `b_world` shift), tactile `load` discrimination (`< 2.5` light vs. `>= 2.5` heavy), and the **frozen K.6 World A counter (`821`, `counter_params[5]`)**.
  - **Must pass `1.000`** across all `4` `(shape × load)` targets and all L2 strata with `0` expensive errors and `max |Δθ_cnt| = 0.0`.

### 1.2 Shared Vocabulary, Surface Syntax & T1 Split

Uses the **exact same run-scoped `16`-token lexicon** as L1 (`LEX_1, LEX_2, LEX_3` keep their exact integer IDs from L1!), activating `LEX_PICK, LEX_PUT, LEX_KEY, LEX_BALL, LEX_LIGHT, LEX_HEAVY, LEX_NOT`.

- **Syntax (`L_MAX = 8`, `0`-padded):**
  - `pick` positive (`len = 3`): `[PICK, MOD, ROLE]`
  - `pick` negated (`len = 4`): `[PICK, NOT, MOD, ROLE]` (negates modifier) or `[PICK, MOD, NOT, ROLE]` (negates role)
  - `put` positive (`len = 4`): `[PUT, COUNT, MOD, ROLE]`
  - `put` negated (`len = 5`): `[PUT, COUNT, NOT, MOD, ROLE]` or `[PUT, COUNT, MOD, NOT, ROLE]`
- **Exact T1 channel split (`goal_visible = 1`, `24` episodes):**
  - Controller receives `ctrl_goal = [verb_id, count, req_shape, req_load]` (`goal_visible == 1`);
  - Learner receives **only** `L2LearnerFeedback(tokens, realized_verb_id, realized_count, realized_shape_class, realized_load_class, solved)` derived from the episode's own sensory/tactile execution (never `ctrl_goal`).
- **T1 training templates (`12` templates × `2` rotations = `24` episodes):**
  - `4` positive `pick`: all 4 `(light|heavy) (key|ball)`;
  - `4` negated `pick`: `[pick, not, heavy, ball]`, `[pick, heavy, not, ball]`, `[pick, not, heavy, key]`, `[pick, heavy, not, key]` (strictly holding out `[pick, light, not, key]` and `[pick, not, light, key]`, plus `[pick, light, not, ball]` and `[pick, not, light, ball]`);
  - `4` positive `put`: `[put, 1, light, key]`, `[put, 2, light, key]`, `[put, 1, light, ball]`, `[put, 2, heavy, key]` (strictly holding out numeral `3` and `put + not`!).

### 1.3 L2 Evaluation Strata (`goal_visible = 0`)

1. **`l2_grounding` (`8` episodes):** Fresh rotations of seen `pick` (`4`) and `put` (`4`) templates.
2. **`l2_negation_pairs` (`4` pairs = `8` episodes; identical initial room/pose, disjoint valid targets, identical 4-token multiset):**
   - `[pick, light, not, key]` (`light ball`) vs. `[pick, not, light, key]` (`heavy key`)
   - `[pick, light, not, ball]` (`light key`) vs. `[pick, not, light, ball]` (`heavy ball`)
   - `[pick, heavy, not, key]` (`heavy ball`) vs. `[pick, not, heavy, key]` (`light key`)
   - `[pick, heavy, not, ball]` (`heavy key`) vs. `[pick, not, heavy, ball]` (`light ball`)
   - Deterministic order-blind policies must score **`0.000`** both-correct pair accuracy (stochastic uniform chance: `0.500` single-member / `0.250` both-correct).
3. **`l2_cross_task_recomb` (`4` episodes):** `[put, 3, light, key]`, `[put, 3, heavy, key]`, `[put, 3, light, ball]`, `[put, 3, heavy, ball]` — recombining numeral `three` learned only in L1 with `put` learned only on `1, 2` in L2.
4. **`l2_heldout_neg_put` (`4` episodes):** `[put, 2, not, light, key]`, `[put, 2, light, not, key]`, `[put, 1, not, heavy, ball]`, `[put, 1, heavy, not, ball]` — recombining `not` (seen only in `pick`) with `put` (`len = 5` never seen in L2 T1!).

---

## 2. World L3 — Shared-Lexicon Grammar Flip (L3a) & Counterbalanced Fast-Mapping (L3b)

### 2.1 World L3a — Shared-Lexicon Grammar Flip

- Reuses the **exact same `8` L1 opaque token IDs** (`run.lexicon[0..7]`) so grammar acquisition is isolated from lexical relearning.
- Flips **both** structural directions:
  - 1-clause: `[N, V]` (`d_vc = 1`, head-final);
  - 2-clause: `[N_R, V_R, CONN, N_L, V_L]` where surface order is reversed relative to execution order (`d_seq = 1`, `SEQ_REV`: execute right clause first, then left clause).
- Uses the exact same T1 split structure (`36` episodes) and `4` evaluation strata (`grounding`, `minimal_pairs`, `heldout_verb_count`, `cross_context_holdout`) under ordered-event scoring.

### 2.2 World L3b — Counterbalanced 1–2 Shot Fast-Mapping

- `4` counterbalanced folds (`fold ∈ {0, 1, 2, 3}`), assigning a fresh unseen opaque token `tok_new = 200 + fold` to each of the `4` familiar L1 actions (`L1_FWD`, `L1_BWD`, `L1_TL`, `L1_TR`).
- Each fold specifies:
  1. **Zero-shot pre-update eval (`4` episodes):** Unseen counted/multi-clause instructions containing `tok_new` evaluated *before* any scaffolded exposure;
  2. **2-shot scaffolded exposure (`2` episodes, `goal_visible = 1`):** `[tok_new, 1]` and `[tok_new, 2]`;
  3. **Post-update compositional eval (`4` episodes, `goal_visible = 0`):** `[tok_new, 3]`, `[tok_new, 2, then, other, 1]`, `[other, 2, then, tok_new, 1]`, `[tok_new, 1, then, other, 2]`;
  4. **Familiar-word retention eval:** Full L1 `grounding` (`12`) + `minimal_pairs` (`8` pairs) confirming zero forgetting.

---

## 3. Stage 1 Shortcut-Baseline Acceptance Criteria (Gate Seed `832`)

- **L2 Stage 1 baselines (`bag_of_words_l2`, `phrase_memorizer_l2`, `ordered_template_factored_l2`):**
  - `bag_of_words_l2`: **`0.000`** both-correct on `l2_negation_pairs`, `0.000` on `l2_cross_task_recomb` and `l2_heldout_neg_put`;
  - `phrase_memorizer_l2`: **`0.000`** on `l2_cross_task_recomb` and `l2_heldout_neg_put`;
  - `ordered_template_factored_l2` (keyed on `(seq_len, not_pos, offset)`): **`0.000`** on `l2_cross_task_recomb` (`TOK_3` unseen in L2) and **`0.000`** on `l2_heldout_neg_put` (`len = 5` unseen in L2).
- **L3a Stage 1 baselines:** `bag_of_words_l3a` scores **`0.000`** both-correct on L3a `minimal_pairs`; `ordered_template_factored_l3a` scores **`0.000`** on L3a `cross_context_holdout`.
