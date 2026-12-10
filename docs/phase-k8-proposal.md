# Phase K.8 | Replaceable `Numeric ParseSlate` Language Sense, Recursive Discourse, and Raw-Trace Frozen K.5/K.6 Grounding

**Proposed** 2026-12-10 (Revised 2026-12-10 following external pre-freeze review).
**Status** Draft proposal (pre-freeze) following the closure of Phase K.7 on `348ac7e` ([phase-k7-closure.md](phase-k7-closure.md)).
**First design deliverable:** Worked boundary traces ([phase-k8-boundary-worked-traces.md](phase-k8-boundary-worked-traces.md)) walking one nested R1 minimal pair, one R1 ambiguity pair, and one R2 deposit/drop + empty-contact pair through every perimeter, observation, frozen-module, learner-feedback, and scorer-only boundary.
**First contract milestone:** An oracle-executable **World R1** with a frozen `Numeric ParseSlate` perimeter, variable-length (`k = 1, 2 -> 3, 4`) and nested discourse trees (tested up to `k <= 4`, `depth <= 3`), Stage 0 frozen K.6-counter oracle validation, and Stage 1 baselines (including a competitive learned-table tree-traversal baseline) on gate seed `843`.

---

## 1. Motivation: Supporting a Replaceable Prebuilt Language Frontend Properly

Phase K.7 ([phase-k7-closure.md](phase-k7-closure.md)) proved that a `< 18 KiB` language-independent core can ground opaque tokens onto a frozen K.6 counter, handle scope-local negation, flip grammar order, and fast-map new words in 2 examples. However, K.7 left three architectural boundaries explicitly open:

1. **Bounded fixed-length frames:** K.7 operated on flat `int64[8]` sequences with fixed `len = 2` (1-clause) and `len = 5` (2-clause) frames, rather than variable-length or nested discourse trees.
2. **Prebuilt language sense integration:** Earlier work ([language-sense-and-generation-plan.md](language-sense-and-generation-plan.md), [ud_reading_frozen.py](../experiments/ud_reading_frozen.py)) selected, licence-audited, and built **`ReadingSense v1` (`spacy-en-sm-syntax`, MIT, `1.65M` params, `9.08 MB` active disk footprint, zero LLM pretraining, zero static word vectors)** emitting structured `ParseSlate` graphs—but `ParseSlate` has not yet been bridged into Phase K's strictly language-independent numeric core.
3. **L2 reuse & raw-trace grounding caveats:** K.7 L2 used a newly fitted ridge visual classifier on K.5-style features (not a loaded K.5 checkpoint) and received structured outcome summaries (including the simulator's exact deposit count) rather than raw step traces.

**Phase K.8 resolves all three** by specifying a strictly audited **`Numeric ParseSlate` perimeter**, explicit frontend-to-perimeter projection rules (with projection failures counted in the end-to-end denominator), an explicit raw-trace event encoder feeding the frozen K.6 counter, and a pinned, capability-probed K.5 checkpoint.

---

## 2. Primary Claim and `Numeric ParseSlate` Perimeter

**Primary claim:** Phase K.8 tests whether a strictly language-independent numeric core (`src/phase_k8_core/`) consuming a replaceable **`Numeric ParseSlate`** perimeter can:
1. Execute **variable-length and nested binary discourse trees** trained on `k ∈ {1, 2}` and evaluated zero-shot up to the tested bound `k <= 4, depth <= 3` (balanced and skewed shapes, with randomized row/node IDs);
2. Recover intended meaning under **low-margin syntactic ambiguity (`parse_alts`)** using decision-time embodied evidence (local observation or permitted sensing action) under the explicit pragmatic convention that the intended instruction is feasible;
3. Ground opaque lemma IDs and a **raw-trace event encoder** onto **actual frozen K.5 + K.6 checkpoints** strictly from **raw episode step traces + binary terminal `solved` feedback** (zero `ctrl_goal`, zero simulator deposit counts, zero privileged referent labels);
4. Isolate the effect of **curriculum ordering** in pure feedback-only teaching (`goal_visible = 0`) at both final accuracy and matched cumulative interaction cost; and
5. Run unchanged behind the real frozen **`ReadingSense v1`** ([ud_reading_frozen.py](../experiments/ud_reading_frozen.py)) on the tested English subset and under controlled renaming / nonce-word teaching protocols.

### 2.1 `Numeric ParseSlate` Arrays (Zero Strings Inside Core)

Every language frontend (simulated or real) projects into fixed-rank `int64`/`float64` arrays—**storing zero parser hidden vectors in core memory**:

| Array | Shape & Dtype | Columns / Semantics |
|---|---|---|
| `mentions` | `(M_MAX, 6) int64` | `[mention_id, head_lemma_id, mod_lemma_id, num_lemma_id, polarity_flag, coref_group]` *(reserved `coref_group` for future multi-sentence work; not validated in K.8)* |
| `frames` | `(F_MAX, 7) int64` | `[frame_id, pred_lemma_id, arg0_mention, arg1_mention, prep_lemma_id, prep_arg_mention, polarity_flag]` *(explicit `prep_arg_mention` binds target-to-landmark attachment; AMR re-entrancy out of scope)* |
| `discourse_edges` | `(E_MAX, 4) int64` | `[parent_node_id, left_child_id, right_child_id, rel_lemma_id]` (explicit binary tree over frame leaves and internal nodes, plus `root_node_id: int64`) |
| `parse_alts` | `(K_ALT, ...)` + `alt_valid: (K_ALT,) uint8` + `tag_margin: float64` | Up to `K_ALT = 2` candidate `Numeric ParseSlate` trees with validity mask and a **single scalar** `tag_margin` (`ReadingSense v1`'s `min_tag_margin`; never asymmetric fabricated candidate scores) |
| `projection_status` | `int64` scalar | `0 = OK`, `1 = OK_AMBIGUOUS`, `2 = UNSUPPORTED_GRAPH`, `3 = UNSUPPORTED_CONSTRUCTION`, `4 = EMPTY_PARSE` |

**Compatibility scope (AMR/SRL `v2`):** Reserved `role_id` and `coref_group` columns preserve binary layout stability, but K.8 claims compatibility **only with the tested subset** (tree-structured binary discourse + single-frame predicate/argument/prepositional modifier attachments). Shared-argument re-entrancy across predicates (full AMR DAGs) is explicitly out of scope until a projection preserving re-entrant graphs is specified and tested.

### 2.2 Bridging `ReadingSense v1` to `Numeric ParseSlate` (Explicit Projection & Failure Accounting)

`ReadingSense v1` ([ud_reading_frozen.py](../experiments/ud_reading_frozen.py)) emits:
- `DiscourseEdge(kind, src_frame_id, dst_frame_id, marker)` — directed edges between clause frames (a frame-level DAG, **not** a binary tree with explicit internal nodes), and
- `ParseUncertainty(min_tag_margin, mean_tag_margin, alt_attachments, ambiguous_pronouns, is_high_uncertainty)` — token tagger margins and alternative attachment triples `(prep_tok_idx, chosen_head_idx, alt_head_idx)`, **not** a ranked list of two complete parses.

To prevent the "thin" adapter from silently performing semantic grouping or ambiguity resolution:

1. **Deterministic syntactic projection only (zero semantic rules):**
   - Each `PredicateFrame` maps 1-to-1 to a leaf row in `frames` (with `frame_id` in `1..F`).
   - `DiscourseEdge`s are projected into binary `discourse_edges` strictly from the dependency tree's parent/child dominance hierarchy (each `src_frame_id -> dst_frame_id` attachment wraps the current subtree of `src_frame_id` as `left_child_id` and the subtree of `dst_frame_id` as `right_child_id` under a fresh internal `parent_node_id`, ordered by dependency depth / attachment order).
   - If `ReadingSense v1` emits a cycle, disconnected multi-root clause forest without connective edges, or a multi-way flat coordination without deterministic binary attachment, the adapter MUST emit `projection_status = UNSUPPORTED_GRAPH` (never silently invent a semantic grouping).
2. **Ambiguity projection (`parse_alts`):**
   - Controlled R1 discourse-tree alternatives (`alt 0` vs. `alt 1` differing in `discourse_edges`) are represented directly in `K_ALT = 2` slots, with `tag_margin` recorded **once** as a scalar.
   - For `ReadingSense v1` PP-attachment `alt_attachments`, Milestone 1's single-prep-slot schema cannot faithfully represent a noun-attached vs. verb-attached PP without corrupting the PP's object or dropping a second PP; the adapter therefore marks unrepresentable PP alternatives invalid (`alt_valid = [1, 0]`, slot 1 zeroed) and counts them honestly as candidate-coverage misses.
3. **Pre-freeze English adapter projection check (completed under K.8 ledger before perimeter freeze):**
   Implemented in [k8_numeric_parseslate.py](../experiments/k8_numeric_parseslate.py) and logged in [pre-freeze-projection-probe.json](../runs/phase_k8/pre-freeze-projection-probe.json) (byte-reproducible, zero elapsed seconds; timing isolated in [pre-freeze-projection-probe-runtime.json](../runs/phase_k8/pre-freeze-projection-probe-runtime.json)). Scored against independent pre-declared gold specs with topology and listed lexical probes reported separately (`9/9` per-item rooted-tree structural validation, `7/8` topology exact, `3/8` passing listed lexical probes, `1/1` expected rejection, PP alternatives marked invalid as coverage misses; see Table D of [phase-k8-boundary-worked-traces.md](phase-k8-boundary-worked-traces.md)).
4. **Separate coverage & end-to-end denominators:**
   All real-reader evaluations MUST report four numbers separately:
   - `exact_tree_coverage` (fraction of utterances whose `alt 0` matches the gold `Numeric ParseSlate` tree),
   - `gold_candidate_coverage` (fraction where the gold tree appears in `{alt 0, alt 1}`),
   - `execution_accuracy_given_coverage`, and
   - `end_to_end_accuracy` (**counting all projection failures in the denominator**).

### 2.3 Lemma-ID Namespace Ownership, Frontend Swaps, and Nonce Words

A frozen core can have `0.0` parameter drift while every command changes meaning if two frontends assign incompatible integers to `left` and `right`. K.8 therefore freezes the namespace contract:

- **Namespace ownership & lifetime:** The perimeter owns a single monotonic, frontend-agnostic `LemmaTable` mapping normalized lemma strings to opaque `int64` IDs (`0` = pad/empty, `1..V_known` = assigned IDs). Frontends do **not** invent private ID tables; conforming frontends look up IDs in the shared `LemmaTable`.
- **Unseen lemmas:** Any lemma absent from `LemmaTable` receives a fresh monotonic ID `> V_known` (never `0`, never colliding with an existing ID). The core sees only an unseen opaque integer.
- **Three distinct evaluation outcomes (scored separately):**
  1. **Equivalent-frontend swap (`0.0` drift):** Two conforming frontends sharing `LemmaTable` emit identical `Numeric ParseSlate` arrays on paired inputs and produce identical actions with `max |Δθ_core| = 0.0`.
  2. **Consistent renaming invariance (bijective permutation $\pi$):** Applying a consistent bijection $\pi$ to all input lemma IDs **and** identically permuting the core's lemma-indexed binding table produces `0.0` behavioral delta (proving zero string or ID-value shortcuts inside `src/phase_k8_core/`).
  3. **Genuinely unseen / nonce word acquisition:** Introducing unseen nonce words (*"put three dax in the blicket after you grab the wug"*) assigns fresh unseen lemma IDs. Syntax (`ReadingSense v1`) supplies grammatical role (noun vs. verb vs. connective), **not** world reference; the core must acquire the referent/action bindings for those fresh IDs **under a declared few-shot teaching budget** (e.g., `B_nonce` feedback episodes per unseen lemma, measured separately from zero-shot syntactic parsing).

---

## 3. Two-Milestone Structure

### 3.1 Milestone 1 — World R1: Variable-Length & Nested Discourse Over Frozen K.6 Counter

- **Embodied substrate:** K.7's locally aliased `11 × 11` kinematic room (`dims = [0]`, zero absolute coordinates, ordered-event scoring) executed strictly by the **frozen K.6 World A counter (`821`, `counter_params[5]`, `max |Δθ_cnt| = 0.0`)** with clause-local reset.
- **Anti-serialization-shortcut guarantee:** In every R1 episode (train and eval), `frames` row order, `frame_id` values, and `discourse_edges` row order / internal `node_id` values are **randomly permuted** so array serialization order cannot stand in for recursive tree traversal. Within each minimal pair (`r1_nested_precedence_pairs`), **both members reuse the exact same `frames` row permutation and node-ID assignment**, policy state is reset, and feedback is withheld between members so `bag_of_leaf_frames_baseline` receives byte-identical inputs.
- **Language structure (supplied vs. learned):**
  - *Supplied by frontend:* Frame boundaries, uninterpreted predicate/numeral/discourse lemma IDs, and binary `discourse_edges` + `root_node_id` (plus `parse_alts` on ambiguity trials).
  - *Learned by core:* Opaque lemma ID $\to$ embodied action (`FWD, BWD, TL, TR`), numeral (`1..3`), and **per-connective execution direction** (`SEQ_FWD` for `then` vs. `SEQ_REV` for `after` coexisting in the same language).
- **Training exposure (`T1`, `k ∈ {1, 2}` clauses only):**
  - `1`-clause trees (`(V, N)` with numeral `3` seen only on `FWD`) and `2`-clause trees using both `then` and `after` (strictly excluding `(BWD/TL/TR, 3)` from **every** training leaf, including `k = 2` leaves, and holding out all `k = 3, 4` trees and nested combinations).
- **Feedback signal & timing (explicit):**
  - At episode termination (`done` action or step cap), the learner receives **only** the raw step trace `(opaque_action_id, obs_disc)` and a single binary terminal bit `solved ∈ {0, 1}`. Zero per-step shaping, zero partial-clause credit, zero `ctrl_goal`.
- **Evaluation strata (`goal_visible = 0`, frozen updates & retries):**
  1. **`r1_grounding` (`24` eps) & dedicated `r1_numeral_transfer` (`9` eps):** Fresh layouts of seen `k = 1, 2` combinations, with held-out `(BWD/TL/TR, 3)` scored on its own dedicated `/9` denominator.
  2. **`r1_length_and_shape_extrap` (`k = 3, 4`, `depth <= 3`):** Zero-shot trees mixing `then` and `after`, stratified and reported separately by **length (`k = 1, 2, 3, 4`)**, **tree depth (`d = 0, 1, 2, 3`)**, and **4-leaf tree shape** (`balanced: ((A r1 B) r2 (C r3 D))` vs. `left_skewed` vs. `right_skewed`).
  3. **`r1_nested_precedence_pairs`:** Minimal pairs with identical initial observation, identical leaf frames (same multiset of `(pred, num)` and pair-shared permutation), and identical connective multisets differing only in binary grouping—e.g., `A then (B after C)` vs. `(A then B) after C`. Validity is gated on the **scorer's expanded observable event sequences** (`target_events`): both members must be solvable and `target_events(M_1) != target_events(M_2)` (distinct final poses are not required).
  4. **`r1_parse_ambiguity` (syntactic attachment ambiguity + decision-time information contract):**
     - **Same lexical leaves and connectives in both parses:** `alt 0` and `alt 1` share identical `mentions` and `frames` (e.g., `A=TL, B=TR, C=FWD`) and differ **only** in `discourse_edges` (`A then (B after C)` $\to$ `[TL, FWD, TR]` vs. `(A then B) after C` $\to$ `[FWD, TL, TR]`).
     - **Paired worlds `(W_0, W_1)`** swap which adjacent wall is open (e.g., North blocked / West open vs. North open / West blocked), exposing only K.7's **opaque permuted `obs_disc` local-wall code** (`[focal_id, k_local, local_code]`).
     - **Calibration & decision-time commitment:** From ledger-logged raw `(local_code_t, opaque_action_id_t) -> (exec_succeeded, local_code_{t+1})` transitions, the agent builds an empirical affordance/turn table and commits to `chosen_alt ∈ {0, 1}` **before** emitting any motion action (with optional bounded `LOOK` sensing `<= S_max` if needed; recovery after bumping does not count as first-choice disambiguation).
     - **Counterbalancing & metrics:** Candidate index (`0` vs. `1`) is balanced 50/50 with scalar `tag_margin` (no asymmetric candidate prior). Report `first_choice_accuracy`, `both_worlds_correct`, `sensing_cost`, and `eventual_execution_accuracy` separately.
- **Isolated feedback-curriculum ablation (`goal_visible = 0`):**
  - Compares **`feedback_ordered`** (`k = 1` before `k = 2`), **`feedback_shuffled`** (mixed `k = 1, 2`), and **`feedback_reversed`** (`k = 2` before `k = 1`).
  - Paired on the **exact same episode multiset, room layouts, initial parameters, retry ceiling, and model-ranked proposal policy**.
  - Records downstream differences (cumulative interactions/steps, successful examples, parameter updates) and reports **both** final held-out accuracy **and** accuracy at **equal cumulative interaction cost** (matched-budget learning curves).

### 3.2 Milestone 2 — World R2: Pinned Frozen K.5 + K.6 Reuse, Learned Raw-Trace Event Encoder, and Real `ReadingSense v1` Bridge

#### 3.2.1 Frozen K.5 Artifact & Capability Specification
Phase K.5 ([phase-k5-closure.md](phase-k5-closure.md), `5253f69`) validated `src/phase_k5_core/agent.py` (`export()`/`restore()`) and `src/phase_k5_core/evidence.py` (`Model`), but closure saved JSON result reports rather than a standalone binary checkpoint file on disk. Furthermore, `Model` in `src/phase_k5_core/evidence.py` stores a **single visual prototype vector** (`values[0, :32]`) and a **single tactile load interval** (`values[0, -2:]`):
- **Callable input/output:**
  - `Model.visual(features: float64[N, 32], enabled: bool) -> float64[N]` (1-D cosine similarity in `[-1, 1]` to K.5's calibrated `EF_ACQUIRE` prototype),
  - `Model.interval() -> float64[2]` (tactile load prediction interval `[mu - w, mu + w]`, flagging `LOAD_OUTLIER` on heavy objects).
- **Pre-contract artifact lock & capability probe:**
  Before freezing the R2 contract, K.8 will:
  1. Deterministically export a frozen K.5 checkpoint from closed revision `5253f69` on K.5 gate seed `791` to `runs/phase_k8/artifacts/k5_seed791_calibrated.bin`, recording exact git revision, artifact path, SHA-256 digest, and calibration history in the R2 contract;
  2. Probe all planned R2 object contrasts (`key` vs. `ball`, `light` vs. `heavy`, etc.) on held-out objects using **only** `Model.visual` and `Model.interval` outputs (verifying what K.5 actually separates—e.g., key-shaped vs. ball-shaped visually and light vs. heavy tactilely, without assuming K.5 visually separates `fixed` from `key`);
  3. Forbid privileged referent labels in the Stage 0 R2 oracle (the oracle uses the same frozen K.5 outputs + tactile interaction); and
  4. Include a **matched K.5-masked ablation (`enabled=False`)** in R2 evaluation to measure exactly how much frozen K.5 visual output contributes beyond tactile history.

#### 3.2.2 Raw-Trace Event Encoder & K.6 Counter Boundary
In `src/phase_k6_core/counter.py`, `advance(params, value, event)` consumes an already-encoded 3-D one-hot event vector `EVENTS[EVT_INC | EVT_DEC | EVT_NULL]`. In K.6, seed `825` failed B2 event disambiguation because consumption and recipient toggling coincided throughout calibration ([phase-k6-closure.md](phase-k6-closure.md)).

K.8 therefore makes the raw-trace event encoder an explicit, audited component:
- **Who learns it:** A language-independent event-grounding module inside `src/phase_k8_core/` maps each raw step transition `(obs_t, action_t, obs_{t+1}, carried_load_t, carried_load_{t+1})` to `{EVT_INC, EVT_DEC, EVT_NULL}` before calling the **frozen** K.6 `Counter.advance` (`max |Δθ_cnt| = 0.0`).
- **Feedback & timing:** Updated strictly from episode-level `(raw_step_trace, solved ∈ {0, 1})` at episode termination during R2 calibration/training; frozen during evaluation. Zero simulator `hidden_box_count` or per-step event labels reach the learner.
- **Identifiability guarantee (complete matched episodes):** R2 calibration and the R2 readiness gate MUST include complete matched episodes (with final observation, other success conditions satisfied, and enough true deposits that each rival encoder—`load_dropped`, `recip_changed`, `ACT_DROP & at_recipient`, and `load_dropped & recip_changed`—predicts a different terminal `solved` bit on at least one episode; see Trace C.1 in [phase-k8-boundary-worked-traces.md](phase-k8-boundary-worked-traces.md)).
- **Separate scoring (preventing offsetting count errors):** Feed the **exact same raw traces** through both an **oracle event encoder** and the **learner's event encoder**, and report three metrics separately:
  1. `event_identification_accuracy` (per-step `{EVT_INC, EVT_DEC, EVT_NULL}` macro-F1 and exact-trace match),
  2. `final_count_exact_accuracy` (exact integer match of decoded K.6 counter value against the **scorer's true count**, not just `stop()` agreement), and
  3. `task_success_rate`.

#### 3.2.3 Spatial-Relational Minimal Pairs (Room-Sensitivity + Guaranteed-Zero Language Control) & Chained Commands
- **Spatial-relational minimal pairs (`prep_lemma_id` + `prep_arg_mention`):**
  1. *Room-sensitivity pair:* Two visually/tactilely identical candidate keys + one landmark (`heavy ball`), swapping which key is adjacent to the landmark.
  2. *Guaranteed-zero language control:* Hold the **entire room fixed** with one identical key beside `heavy ball` and a second identical key beside `heavy box`, varying **only** which landmark the utterance names. Masking `prep_lemma_id` and `prep_arg_mention` produces **byte-identical** inputs `(obs_0, mentions, frames)` with disjoint accepted targets $\implies$ `0.000` both-correct.
- **Scope-local negation & multi-clause commands:**
  Negated clauses (`polarity_flag = -1`) and variable-length chained commands (*"pick light key then put 2 heavy key"*) executed over frozen K.5 + K.6.
- **Real `ReadingSense v1` bridge test:**
  Evaluates the tested English subset and the three namespace/nonce outcomes (§2.3) through frozen [ud_reading_frozen.py](../experiments/ud_reading_frozen.py) $\to$ deterministic `Numeric ParseSlate` adapter $\to$ `src/phase_k8_core/`.

---

## 4. Stage 0 Oracle, Stage 1 Baselines & Stage 2 Controls

### 4.1 Stage 0 Oracles
- **R1 Stage 0 Oracle:** Frozen K.6 counter executor on all R1 strata (`k = 1..4`, balanced/skewed shapes, nested `then`/`after`, decision-time observable ambiguity pairs).
- **R2 Stage 0 Oracle:** Uses **only** the pinned frozen K.5 outputs (`Model.visual`, `Model.interval`) + tactile state + oracle event encoder + frozen K.6 counter (zero privileged referent labels), establishing solvability on all R2 strata with `0` expensive errors.

### 4.2 Stage 1 Baselines (Run *Before* Agent Design)
1. **Competitive R1 baseline (`two_entry_table_tree_baseline`, independently runnable in Stage 1):**
   - Uses a **standalone shared leaf learner** trained strictly from a serialized `T1` terminal-feedback transcript (`k = 1` episodes for verb/numeral bindings, plus identifiable `k = 2` episodes where `SEQ_FWD` and `SEQ_REV` produce disjoint `target_events` on the same room/clauses so both connective directions are uniquely identifiable), with all training interactions charged in the K.8 ledger. Both `two_entry_table_tree_baseline` and the later Stage 2 agent can be evaluated from the exact same serialized `T1` transcript.
   - Combines those learned leaf bindings + a 2-entry connective-direction table with generic recursive binary tree traversal. (Establishes whether compositional generalization comes from the supplied syntax + learned lexical/connective bindings; if it matches the full agent, that is reported transparently as a primary scientific finding.)
2. **`k7_fixed_frame_baseline`:** K.7-style fixed `k <= 2` flat parser; must fail `r1_length_and_shape_extrap` (`k = 3, 4`) and `r1_nested_precedence_pairs`.
3. **Audited negative controls (matching exact input invariance):**
   - `bag_of_leaf_frames_baseline` (strips `discourse_edges` / tree grouping): receives **byte-identical inputs** on `r1_nested_precedence_pairs` with disjoint target traces $\implies$ must score `0.000` both-correct.
   - `prep_blind_baseline` (zeros `prep_lemma_id` / landmark attachment): receives identical inputs on R2 spatial-relation pairs $\implies$ must score `0.000` both-correct.
   - `polarity_blind_baseline` (zeros `polarity_flag`): receives identical inputs on R2 negation pairs $\implies$ must score `0.000` both-correct.
   - `top1_parse_blind_baseline` (always selects `parse_alts[0]` ignoring embodied observation): must score `0.000` both-correct on counterbalanced `r1_parse_ambiguity` pairs.

### 4.3 Stage 2 Controls
1. Frozen K.5 & K.6 skill-drift checks (`max |Δθ_k5| = 0.0`, `max |Δθ_cnt| = 0.0`);
2. Isolated curriculum-order ablation (`feedback_ordered` vs. `feedback_shuffled` vs. `feedback_reversed`) at both final accuracy and equal cumulative interaction cost;
3. R2 matched K.5-masked ablation (`Model.visual(..., enabled=False)`);
4. R2 oracle-event-encoder vs. learner-event-encoder comparison (reporting event ID, final count, and task success separately);
5. Real `ReadingSense v1` projection coverage suite + three-outcome namespace/nonce evaluation (§2.3).

---

## 5. Seed Allocation, Cost Accounting, and Execution Order

Phase K.7 reserved seeds `832–842` (`838–842` unburned confirmation seeds; [phase-k7-closure.md](phase-k7-closure.md)). **Phase K.8 uses fresh seed block `843–853`**:

- **Gate seed:** `843` (used for **both** the R1 readiness gate and a separate R2 readiness gate)
- **Development seeds:** `844–847` (touched only after the respective readiness gate passes on `843`)
- **Smoke seed:** `848` (clean commit + explicit human approval; runner exits non-zero on any gate failure)
- **Confirmation seeds:** `849–853` (unburned; human gate)

### 5.1 Complete Compute & Storage Accounting
All pre-freeze tests, gates, probes, and runs are logged via `experiments/k8_cost_ledger.py` (`runs/phase_k8/cost-ledger.jsonl`) before the very first command:
- **Measured time/work MUST include:** frontend parser inference (`ReadingSense v1`), alternative generation (`parse_alts`), adapter projection, grounding search, sensing steps, and episode retries.
- **Storage MUST be reported separately** for (a) frozen frontend (`ReadingSense v1`: `9.08 MB` active disk, `1.65M` params), (b) frozen K.5 + K.6 checkpoints, (c) perimeter `LemmaTable` / adapter state, and (d) `src/phase_k8_core/` checkpoint (`K801` raw numeric binary).

### 5.2 Execution Sequence (With Separate R1 and R2 Readiness Gates on `843`)
1. **Cost ledger & pre-freeze projection probe (done):** Created `experiments/k8_cost_ledger.py` (`runs/phase_k8/cost-ledger.jsonl`) and ran `experiments/k8_projection_probe.py` before freezing the shared `Numeric ParseSlate` perimeter.
2. **Worked boundary traces (done):** Finalized [phase-k8-boundary-worked-traces.md](phase-k8-boundary-worked-traces.md) with fully numeric Trace A/B/C and live Table D outputs.
3. **Milestone 1 (R1) contract & gate on `843`:** Review and freeze `docs/phase-k8-r1-world-gate-contract.md` (with explicit numerical thresholds, denominators, and failure dispositions), implement World R1 + `Numeric ParseSlate` + Stage 0 K.6-counter oracle + Stage 1 baselines (`two_entry_table_tree`, `k7_fixed_frame`, `bag_of_leaf_frames`, `top1_parse_blind`), and report on gate seed `843`.
4. **R1 Agent Design & `G-K8-1` on `843`:** Write `docs/phase-k8-agent-design.md`, implement `src/phase_k8_core/` (`0` static violations, `K801` raw binary), pass `G-K8-1` on `843`, and run R1 development validation on `844–847`.
5. **Milestone 2 (R2) Readiness Gate on `843` (BEFORE touching `844–847`):** Freeze `docs/phase-k8-r2-world-gate-contract.md` with explicit numerical thresholds, denominators, and failure dispositions; run on gate seed `843`:
   - R2 unit tests & static audit,
   - Pinned K.5 (`5253f69` / seed `791`) + K.6 (`821`) artifact loading & SHA-256 verification,
   - Held-out K.5 capability probe (using only `Model.visual` + `Model.interval`),
   - R2 trace identifiability check (paired drop vs. deposit & empty-contact vs. deposit traces),
   - Real `ReadingSense v1` English projection coverage suite (including mixed connectives, ambiguous attachment, and unsupported construction),
   - R2 Stage 0 oracle and Stage 1 targeted negative controls (`prep_blind`, `polarity_blind`) on `843`.
6. **R2 Agent Validation & Stop Gate:** Pass `G-K8-2` on `843`, validate R2 on development seeds `844–847`, and stop for human review before smoke seed `848`.

---

## 6. Prior Work Summary

Detailed search records, primary links, and evidence tags are recorded in [prior-work.md](prior-work.md) under *Phase K.8 pre-design (2026-12-10)*:
- **Deep biaffine dependency parsing (`Dozat & Manning 2017`) [abstract]:** Separates syntactic head/relation extraction from lexical world knowledge (`arXiv:1611.01734`), motivating `ReadingSense v1` as a replaceable zero-LLM peripheral.
- **Abstract Meaning Representation (`Banarescu et al. 2013`) [abstract]:** Graph-structured predicate-argument representation with semantic roles (`W13-2322`), motivating reserved `role_id` and `coref_group` columns (while restricting K.8's claim to the tested tree/single-frame subset).
- **Grounded compositional command understanding (`Tellex et al. 2011`) [abstract]:** Maps hierarchical spatial-language parse trees onto grounded robotic actions and spatial relations (`AAAI 2011`), informing R2's grounded disambiguation and relational NPs inside a compact language-independent core.
