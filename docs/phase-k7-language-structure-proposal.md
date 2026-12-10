# Phase K.7 | Grounded Language Structure from Embodied Experience

**Proposed** 2026-12-09. **Revised** 2026-12-09 (after review). **Status** Draft proposal following the closure of Phase K.6 on `11cb2281` ([phase-k6-closure.md](phase-k6-closure.md)).

**First contract milestone:** An **oracle-executable World L1** with a frozen T1 teaching-channel array contract, verified ordered-event scoring, and a strong Stage 1 ordered template baseline—establishing a clean foundation before expanding to Worlds L2 and L3.

---

## 1. Motivation: Language as a Parallel Sense Grounded in Existing Skills

Phases K.4, K.5, and K.6 established an embodied agent that navigates (`move`, `turn`), manipulates objects (`pick`, `drop`, `deposit`), discriminates visual shapes and tactile `load` across world shifts (`b_world`) and decoys (K.5), and maintains a domain-independent internal count across worlds (K.6). However, every task in K.4–K.6 arrives through a fixed numeric goal slot (`obs.prompt[0] = target_n`).

**Phase K.7 asks one central question:** Can a learner map opaque integer token sequences onto **frozen embodied skills**—learning lexical bindings and bounded composition rules over a declared inventory of embodied predicates—and reuse those mappings in unseen combinations, order-sensitive contrasts, flipped grammars, and 1–2 shot fast-mapping?

---

## 2. Principle, Primary Claim, and Scope

### 2.1 Primary Claim and Declared Syntax-to-Semantics Mapping

**Primary claim:** Phase K.7 tests **learning lexical bindings and bounded composition rules over a declared inventory of embodied predicates** (actions, visual/tactile object predicates, numerals bound to K.6's counter, negation, and clause sequencing) from grounded embodied experience, while keeping the underlying K.5/K.6 skills frozen during language evaluation.

To make structural claims concrete, both sides of the mapping are declared explicitly:
- **Syntactic side (surface token spans):** Opaque `int64` tokens composed via bounded unary/binary span combinators—modifier attachment `MOD(m, r)`, scope-local negation `NEG(p)`, count attachment `QUANT(v, n)`, forward sequencing `SEQ_FWD(c1, c2)` (`then`), and order-reversing sequencing `SEQ_REV(c1, c2)` (`after`).
- **Semantic side (embodied goal algebra over K.5/K.6 predicates):**
  - `MOD(m, r)` $\mapsto$ predicate intersection $\llbracket m \rrbracket \cap \llbracket r \rrbracket$ over scene candidates;
  - `NEG(p)` $\mapsto$ predicate complement $\Omega_{\text{cand}} \setminus \llbracket p \rrbracket$ over the room's candidate objects;
  - `QUANT(v, n)` $\mapsto$ bind K.6's clause-local counter target to $\llbracket n \rrbracket$ for action/event $\llbracket v \rrbracket$;
  - `SEQ_FWD(c1, c2)` $\mapsto$ ordered execution $(\llbracket c_1 \rrbracket;\, \llbracket c_2 \rrbracket)$ with clause-local counter reset between clauses;
  - `SEQ_REV(c1, c2)` (`after`) $\mapsto$ **order-reversing** (anti-homomorphic) execution $(\llbracket c_2 \rrbracket;\, \llbracket c_1 \rrbracket)$ with clause-local counter reset.

The learner is **not** given a word-to-predicate dictionary or parse tree; it must infer both the lexical bindings and which surface order implements each semantic operation.

### 2.2 Key Design Invariants

- **Strict language independence:** Language enters `src/phase_k7_core/` solely as a fixed-rank `int64` token array `tokens[L_max]` (`0` = pad) through the numeric perimeter of [language-independent-architecture.md](language-independent-architecture.md). Zero English strings or string-keyed dicts exist inside the core.
- **Run-scoped shared vocabulary vs. per-seed permutation:** Within a run (seed), **L1 and L2 share a single stable opaque lexicon** (so the token for `three`, `then`, etc. has the exact same integer ID in L1 and L2). Token IDs are freshly permuted **across seeds**. Only explicitly designated fresh-lexicon controls (such as secondary `L3a-fresh`) re-permute the lexicon within a run.
- **Identical initial observations and disjoint accepted executions on minimal pairs:** Every minimal-contrast pair uses the **exact same initial observation** (room layout, object positions, features, agent pose) and **disjoint accepted execution traces**. Under these conditions, any deterministic order-blind policy achieves **`0.0` both-correct pair accuracy**. Both **single-member accuracy** and **both-correct pair accuracy** are reported separately, along with explicit chance levels for any stochastic baseline (e.g., `0.50` single-member and `0.25` both-correct pair for uniform random selection between the two disjoint executions).
- **Exact terminology for transfer vs. extrapolation:**
  - `put 3 light key` (where `three` was taught only in L1 on `move` and `put` was taught only on `1, 2`) is called **cross-task recombination of a known numeral**, not numerical extrapolation.
  - **Numerical extrapolation** is reserved strictly for testing beyond the trained counting range (e.g., `4, 5` via K.6's frozen counter when compositional numerals or direct K.6 probes are evaluated).
- **Oracle-verified skill interface before parser training:** Before any language learner runs, the exact embodied executor must pass an **oracle-goal validation** (evaluator-generated numeric goals) on all planned L1, L2, and L3 fixtures—including a positive control showing the frozen substrate can select every negated/non-negated target combination in L2.

**Out of scope for K.7 (deferred to later phases):**
- **Language production / narration** (deferred to K.7b once structural comprehension is verified);
- **Unbounded center-embedded recursion / `Dyck-2` stacks**;
- **Open-ended natural English text, pretrained LLMs, or frozen UD parsers**;
- **Real pretrained vision/speech encoders**.

---

## 3. Teaching Channel Specification (Exact Arrays Visible to Controller vs. Learner)

To prevent goal-graph leakage and make the supervision regime unambiguous, the arrays visible to the **embodied controller** and the **language learner** are strictly separated and frozen:

| Phase | Flag | Visible to Embodied Controller | Visible to Language Learner | Claim Isolated |
|---|---|---|---|---|
| **T1 (Trajectory-Grounded Joint Attention — Primary)** | `goal_visible = 1` | Standard K.5/K.6 observation + `ctrl_goal` (numeric target spec so the frozen controller can solve the task) | `tokens[L_max]`, `realized_event_trace` (ordered numeric log of realized qualifying actions, picked/deposited object features & `load`, and clause counts), and terminal `solved in {0, 1}`. **Does NOT see `ctrl_goal`.** | Cross-situational grounding + structure learning from embodied experience paired with opaque utterances. |
| **T2 (Interactive Language-Only Refinement, bounded `K_T2`)** | `goal_visible = 0` | Standard K.5/K.6 observation + learner's inferred goal only (`ctrl_goal` zeroed) | `tokens[L_max]`, own `realized_event_trace`, and terminal `solved in {0, 1}` | Execution-feedback refinement without goal scaffolding. |
| **Eval (Frozen Language-Only)** | `goal_visible = 0`, `weights_frozen = 1` | Standard K.5/K.6 observation + learner's inferred goal only (`ctrl_goal` zeroed) | `tokens[L_max]` only; zero feedback hints, zero weight updates | Pure language-driven comprehension and generalization. |

**Stage 2 supervision-regime controls (separating supervision value from embodied-trajectory value):**
1. **Goal-spec-only T1 control:** Learner sees `(tokens, ctrl_goal, solved)` directly *without* `realized_event_trace`. Comparing primary T1 vs. goal-spec-only T1 vs. combined `(ctrl_goal + trace)` tests whether embodied experience adds value over direct structured goal supervision (and how much gap remains when `ctrl_goal` is hidden).
2. **No-scaffolding control:** `goal_visible = 0` from episode 0 (sparse terminal `solved` feedback only), measuring the total sample-efficiency value of joint-attention scaffolding.

---

## 4. World Specifications and Oracle Skill-Interface Requirements

### 4.1 Milestone 1 — World L1: Actions, Counts, and Sequential Structure

World L1 is the **first contract milestone**: it is built, oracle-validated, and benchmarked against Stage 1 baselines before L2/L3 are frozen.

- **Embodied substrate & required skill-interface extensions (oracle-validated):**
  - Locally aliased kinematic room/corridor (no absolute coordinates, no step counter, preserving K.6 memory).
  - Extensions over K.6 validated by the oracle executor before any parser runs:
    1. **Clause-local counter reset** when transitioning from clause 1 to clause 2;
    2. **Successful-turn counting** (executed `turn_left`/`turn_right` increments the clause counter by `+1`, just as successful `move` does);
    3. **Ordered event-trace scoring:** Episodes are scored against the **ordered sequence of qualifying task events** (e.g., `[TURN_L, MOVE, MOVE]` vs. `[MOVE, MOVE, TURN_L]`), never by final pose alone—preventing a coincidentally matching final state from passing a sequencing test.
- **Run-scoped shared vocabulary (opaque permuted IDs per seed):**
  - Actions: `move_fwd`, `move_back`, `turn_left`, `turn_right`;
  - Numerals: `one`, `two`, `three` (bound to K.6 counter targets `1, 2, 3`);
  - Sequential connective: `then`.
- **Evaluation strata (language-only, `goal_visible = 0`):**
  1. **Grounding:** Fresh layouts with seen `(verb, count)` templates.
  2. **Minimal-contrast order pairs (identical initial observation, disjoint accepted traces):**
     - *Sequence order:* `[turn_left] [1] [then] [move_fwd] [2]` vs. `[move_fwd] [2] [then] [turn_left] [1]`;
     - *Count attachment:* `[move_fwd] [2] [then] [turn_right] [1]` vs. `[move_fwd] [1] [then] [turn_right] [2]`.
  3. **Compositional generalization & cross-context constituent holdout:**
     - Held-out `(verb × count)` combinations (e.g., `three` taught on `move_fwd` only, tested on `move_back` and `turn_left`);
     - **Cross-context constituent holdout:** A specific counted phrase (e.g., `[turn_left] [2]`) seen *only* in clause 1 during T1, evaluated in clause 2 after `then` (and vice versa), directly defeating ordered template classifiers keyed on `(length, connective_pos, offset)`.

### 4.2 World L2 — Object Roles, Modifiers, True Negation, and Counted Manipulation

World L2 composes learned language structure with K.5's visual/tactile object analogy (`b_world` shift) and K.6's replenished opaque-box counter.

- **Embodied substrate, positive control, and permissibility contract (oracle-validated):**
  - `9 × 9` room with `b_world` visual shift, replenished opaque box, and all 4 `(shape × load)` candidate types present in negation-test scenes: `light key`, `heavy key`, `light ball`, `heavy ball` (plus fixed lookalike distractors where applicable).
  - **Oracle positive control:** Before any parser is trained on L2, verify that the frozen K.5/K.6 executor given oracle numeric goals can reliably select and deliver **every** target class (`light key`, `heavy key`, `light ball`, `heavy ball`), confirming that `light not key` (`light ball`) and `not light key` (`heavy key`) are both genuinely executable by the substrate.
  - **Permissibility contract for intermediate actions:** Navigation, tactile `load` probes (picking up a candidate to feel `load` and dropping a non-matching candidate on the floor), and avoiding fixed lookalikes are **permitted** before completion. Depositing a non-matching candidate into the opaque box, or emitting `done` while holding a non-matching candidate (for `pick` goals) or at the wrong deposit count (for `put` goals), counts as a **failure / expensive error**.
- **Additional vocabulary (extending the same run-scoped lexicon as L1):**
  - Manipulation verbs: `pick`, `put` (deliver valid targets to opaque box and emit `done` at target count);
  - Object roles & modifiers: `key`, `ball`, `light`, `heavy`;
  - Scope-local unary negation: `not`.
- **Negation-critical minimal pairs (identical initial scene, disjoint valid referents):**
  - Scene contains `light key`, `heavy key`, `light ball`, and `heavy ball`:
    - **`[pick] [light] [not] [key]`** $\to$ valid referent is **`light ball`** ($\text{light} \wedge \neg\text{key}$);
    - **`[pick] [not] [light] [key]`** $\to$ valid referent is **`heavy key`** ($\neg\text{light} \wedge \text{key}$).
  - Dropping `not` selects `light key` (wrong for *both* members of the pair); attaching `not` to the wrong predicate selects the opposite object.
- **Cross-task recombination stratum (`L1 × L2`):**
  - **`[put] [3] [light] [key]`** where numeral token `three` was taught **only** in World L1 (`move_fwd`) and `put` was taught **only** with `1, 2` in World L2—measuring **cross-task recombination of a known numeral** onto K.6's frozen counter.

### 4.3 World L3 — Isolated Grammar Flip and Counterbalanced Fast-Mapping

- **L3a — Shared-Lexicon Grammar Flip (Primary Grammar-Acquisition Test):**
  - Starts from the trained L1/L2 lexical bindings (same opaque token IDs, isolating grammar acquisition from lexical relearning) and flips constituent order: `count verb` (vs. `verb count`), `noun mod` (vs. `mod noun`), and `clause_B after clause_A` (where `after` reverses execution order relative to surface order).
  - *Secondary optional arm (`L3a-fresh`):* Freshly permutes both lexicon and grammar from a clean K.5+K.6 clone, reported separately to confirm the code can relearn both without hardcoded defaults.
- **L3b — Counterbalanced 1–2 Shot Fast-Mapping:**
  - Starts from the trained L1/L2 checkpoint with structural parameters **frozen** (bounded lexical update only).
  - **Counterbalanced targets:** Across episodes/folds, assign the new opaque token `tok_new` to different familiar meanings (both actions like `move_back`/`turn_right` and object roles like `ball`/`heavy`), rather than a single fixed action.
  - **Three mandatory L3b checks:**
    1. **Zero-shot pre-update control:** Evaluate `tok_new` *before* the 1–2 scaffolded episodes (verifying chance baseline).
    2. **Post-update compositional transfer:** Evaluate `tok_new` zero-shot inside unseen counted and multi-clause instructions (`[tok_new] [2]`, `[tok_new] [then] [move_fwd] [2]`, `[move_fwd] [2] [then] [tok_new] [1]`).
    3. **Existing-word retention check:** Re-evaluate familiar L1/L2 commands after the fast-mapping update to confirm zero catastrophic overwrite of existing bindings.

---

## 5. Gates, Controls, and Baselines

### 5.1 Execution Order & Gate Hierarchy

| Stage / Gate | Scope | Core Criteria |
|---|---|---|
| **Stage 0 (Oracle)** | **L1, then L2/L3** | Oracle executor with evaluator-generated numeric goals passes all L1 ordered-event fixtures and all L2 `(shape × load)` positive controls (`light key`, `heavy key`, `light ball`, `heavy ball`) under the permissibility contract. |
| **Stage 1 (Shortcuts)** | **L1, then L2/L3** | All Stage 1 baselines run *before* Agent Design and fail on their designated structural strata (confirming worlds cannot be shortcutted). |
| **`G-K7-1`** | **World L1** | Passes language-only grounding, minimal-contrast order pairs (both-correct and single-member reported), held-out `(verb × count)`, and cross-context constituent holdouts on ordered-event scoring. |
| **`G-K7-2`** | **World L2** | Passes language-only grounding with K.5 visual ranking and zero decoy deliveries, negation-critical minimal pairs (`light not key` vs. `not light key`), and L1 $\times$ L2 cross-task numeral recombination (`put 3 light key`), including a frozen-K.5/K.6-skills arm. |
| **`G-K7-3`** | **World L3** | Passes L3a shared-lexicon flipped-order grammar (`after` reversal, `count verb`, `noun mod`) and L3b counterbalanced 1–2 shot fast-mapping (beating zero-shot pre-update control while preserving familiar-word retention). |
| **Regressions** | **K.5 / K.6** | K.5 probes (`load`, `matched`, `ablated`, `fixed`) and K.6 direct one-hot counter probes pass with zero structural regression. |

### 5.2 Two-Stage Baselines and Paired Controls

**Stage 1 — World-Validation Baselines (run *before* Agent Design):**
1. **Bag-of-words / multiset baseline (L1, L2, L3a):** Maps unordered token counts to goals; under identical initial observations and disjoint accepted executions, **must get `0.0` both-correct pair accuracy** on deterministic minimal-contrast pairs (single-member accuracy and stochastic chance levels reported separately).
2. **Strong ordered template baseline (L1, L2, L3a):** Classifier keyed on `(sequence_length, pad_mask, connective_position, token_at_offset_from_connective)`—can plausibly pass fixed-template training and even re-fit a separately trained flipped grammar, but **must fail** cross-context constituent holdouts (e.g., known modified/counted phrase appearing in the held-out clause position) and `L1 × L2` cross-task recombination.
3. **Whole-phrase memorizer / lookup table (L1, L2, L3b):** Stores exact seen token tuples $\to$ goals; **must fail** held-out compositions (`0%` on unseen tuples) and L3b fast-mapping.

**Stage 2 — Same-Architecture Controls (run *after* K.7 Agent Design exists):**
1. **Frozen-K.5/K.6-skills arm:** Locks all K.5 perception and K.6 counter parameters (`max |Δθ| = 0.0`) during language training and evaluation.
2. **T1 supervision-regime comparison:** Compares primary trajectory-grounded T1 `(tokens, trace, solved)` against **goal-spec-only T1** `(tokens, ctrl_goal, solved)` and **no-scaffolding T1** `(tokens, solved)` to separate the value of embodied trajectories from the value of additional supervision as a whole.
3. **Structure-reset control (L3b):** Resets structural-binding parameters before L3b's 1–2 shot update; **interpreted alongside its performance on familiar L1/L2 commands** so global parser disruption is never conflated with selective loss of fast-mapping structure.

---

## 6. Seed Allocation, Cost Accounting, and Execution Sequence

Phase K.6 reserved seeds `821–831` (`827–831` unburned confirmation seeds; [phase-k6-closure.md](phase-k6-closure.md#L3)). **Phase K.7 uses fresh seed block `832–842`**:

- **Gate seed:** `832` (K.7 oracle, Stage 1 baselines, unit tests, and gate checks).
- **Development seeds:** `833–836` (used only after unit tests and gate seed `832` pass cleanly).
- **Smoke seed:** `837` (unburned; requires frozen contract on a clean git commit + user approval).
- **Confirmation seeds:** `838–842` (unburned; human gate).

**Phased execution sequence (per `AGENTS.md` and [computation-reporting.md](computation-reporting.md)):**
1. Set up `experiments/k7_cost_ledger.py` before the very first command (`runs/phase_k7/cost-ledger.jsonl`).
2. **Milestone 1 (L1 foundation):** Freeze the **K.7 L1 World & Gate Contract** (`docs/phase-k7-l1-world-gate-contract.md`), implement World L1 + T1 teaching-channel arrays + ordered-event scorer + unit tests, pass **Stage 0 oracle executor validation**, and run the **Stage 1 baseline report** (bag-of-words, strong ordered template classifier, whole-phrase memorizer) on gate seed `832`.
3. **Milestone 2 (L2 & L3 worlds):** Extend the frozen world contract to L2 (with oracle positive control over all 4 `shape × load` targets and permissibility contract) and L3 (shared-lexicon grammar flip + counterbalanced fast-mapping), and run Stage 0 oracle + Stage 1 baselines.
4. **Milestone 3 (Agent Design & Core):** Write `docs/phase-k7-agent-design.md` (with theoretical time/storage complexities and explicit Stage 2 control handles), implement `src/phase_k7_core/`, pass static language-independence audit (`0` violations), gate seed `832`, K.5/K.6 regressions, and Stage 2 controls, then validate on dev seeds `833–836`.

---

## 7. Prior Work Summary

Detailed search records, primary links, and evidence tags are recorded in [prior-work.md](prior-work.md) under *Phase K.7 pre-design (2026-12-09)*.

- **Cross-situational word learning (`Siskind 1996`; `Yu & Smith 2007`) [abstract]:** Word-to-meaning mappings can be inferred under referential uncertainty across co-occurring utterances and scenes without explicit word alignments; K.7 applies this to opaque tokens paired with realized K.5/K.6 event traces.
- **Weakly supervised grounded semantic parsing (`Artzi & Zettlemoyer 2013`) [abstract]:** Instruction-to-action parsers can be learned from execution feedback without gold parse trees; K.7 isolates trajectory-grounded vs. goal-spec-only vs. sparse-feedback supervision inside a language-independent core.
- **Compositional generalization & grounded instruction benchmarks (`Lake & Baroni 2018`, `SCAN`; `Ruis et al. 2020`, `gSCAN`; `Chevalier-Boisvert et al. 2019`, `BabyAI`) [abstract]:** Standard sequence models fail systematic unseen compositions, cross-context constituent shifts, and novel modifier combinations even when in-distribution accuracy is near 100%.
- **Environmental drivers of systematicity & fast-mapping (`Hill et al. 2020`) [abstract]:** Situated embodiment and structured contrast across object/action contexts improve systematic generalization and fast-mapping compared to disembodied sequence training.
