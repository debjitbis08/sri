# Phase K.8 Milestone 2 — World R2 (Frozen K.5 + K.6 Raw-Trace Grounding & Real `ReadingSense v1` Bridge) World-Gate Contract

**Date:** 2026-12-10 (Frozen 2026-12-10 following pre-freeze review sign-off)
**Status:** **Frozen**
**Prerequisites (complete & ledgered):**
- Milestone 1 (`World R1`) validated on gate `843` and dev `844–847` (`5/5` seeds passing `15/15` gates, `0/725` per-fixture trace mismatches): [phase-k8-r1-development-validation-results.md](phase-k8-r1-development-validation-results.md)
- Pinned R1 `feedback_ordered` `K801` checkpoint (`seed = 843`): `runs/phase_k8/artifacts/r1_seed843_ordered.k801` (`7,392 B`, SHA-256 `aa9c9ced497f88563c897838b1c75f0323b21897b9fed0aab05be90184608d9a`, exported under ledger label `r1-pin-k801-843`, verified byte-exact against `r1-gate-843.json`)
- Reconstructed K.5 artifact & held-out capability probe:
  - Scientific receipt (zero elapsed seconds, byte-reproducible): [r2-k5-probe-843.json](../runs/phase_k8/r2-k5-probe-843.json)
  - Runtime receipt: [r2-k5-probe-843-runtime.json](../runs/phase_k8/r2-k5-probe-843-runtime.json)
  - Probe & pinning script: [k8_k5_pin_and_probe.py](../experiments/k8_k5_pin_and_probe.py) (`r2-k5-pin-and-probe-843-pass2`, `11.366 s` in [cost-ledger.jsonl](../runs/phase_k8/cost-ledger.jsonl))
- Frozen K.6 World A counter (`seed = 821`, `21/21` probes, `40 B`, `params_sha256 = 9649a1f9c3a60a8f7bc2de7b3ac8de5dd6a8ddb49386945ec3a1174cb6a121dc`).

---

## 1. Pinned Reconstructed K.5 Artifact & Empirical Capability Boundary

### 1.1 Artifact Provenance (Reconstructed From Closed Revision `5253f69`)
`git diff 5253f69 -- src/phase_k5_core/ experiments/phase_k5_worlds.py experiments/phase_k5_agent.py` is **0 bytes** (core, worlds, and calibration driver all match closed revision `5253f69`):

| Field | Pinned Value |
|---|---|
| **Description** | Checkpoint reconstructed from closed K.5 revision `5253f69` (`experiments.phase_k5_agent`) |
| **Checked paths vs. `5253f69`** | `src/phase_k5_core/`, `experiments/phase_k5_worlds.py`, `experiments/phase_k5_agent.py` (`0 B` diff) |
| **Calibration seed** | `791` (`4` familiar contrast episodes, `fit_counts = [4, 4]`, `load_interval = [0.798819, 1.263738]`) |
| **Export command** | `.venv/bin/python experiments/k8_cost_ledger.py --label r2-k5-pin-and-probe-843-pass2 --seed 843 -- .venv/bin/python -m experiments.k8_k5_pin_and_probe` |
| **Artifact path** | `runs/phase_k8/artifacts/k5_seed791_calibrated.bin` |
| **Byte counts** | `3,936,288 B` total K.5 checkpoint (`284 B` K.5 `Model.index + Model.values`) |
| **SHA-256** | `5e30e3a6683415cb20bc79a7c99bfa496375a9c640857247e096a54c2ed485f1` |
| **Callable I/O** | `Model.visual(feat_32d: float64[N, 32], enabled: bool) -> float64[N]`; `Model.interval() -> float64[2]` |
| **Drift constraint** | `max \|Δθ_k5\| = 0.0` across all R2 calibration, training, and evaluation |

### 1.2 Pre-Declared Held-Out Capability Probe Results (`32` Unseen Domains, Seed `843`)
Class and referent labels are strictly scorer-only. Observed hits/misses from [r2-k5-probe-843.json](../runs/phase_k8/r2-k5-probe-843.json):

| Stage | Contrast (Scorer-Only Labels) | Expected | Observed Hits / Misses (`/32`) | K.5-Masked Strict Ranking Wins (`enabled=False`) | Mean Scores / Margin |
|---|---|---|---:|---:|---|
| **Pre-contact** (`Model.visual`) | `light_key` vs. `light_ball` | Separable | **`32/32`** (`0` misses) | `0/32` *(all `0.0` ties)* | `+0.952` vs. `+0.300` (`min +0.082`) |
| **Pre-contact** (`Model.visual`) | `heavy_key` vs. `light_ball` | Separable | **`32/32`** (`0` misses) | `0/32` *(all `0.0` ties)* | `+0.966` vs. `+0.300` (`min +0.082`) |
| **Pre-contact** (`Model.visual`) | `light_key` vs. `heavy_key` | Not separable | **`6/32`** (`26` misses) | `0/32` *(all `0.0` ties)* | `+0.952` vs. `+0.966` (`min -0.199`) |
| **Pre-contact** (`Model.visual`) | `light_key` vs. `fixed_key` | Not separable | **`11/32`** (`21` misses) | `0/32` *(all `0.0` ties)* | `+0.952` vs. `+0.955` (`min -0.199`) |
| **Post-pickup** (`Model.interval` + `load`) | `light_key` (in) vs. `heavy_key` (out) | Separable | **`32/32`** (`0` misses) | — | `in=32/32`, `out=32/32` |
| **Post-pickup** (`Model.interval` + `load`) | `light_ball` (in) vs. `heavy_key` (out) | Separable | **`32/32`** (`0` misses) | — | `in=32/32`, `out=32/32` |
| **Post-pickup** (`Model.interval` + `load`) | `light_key` vs. `light_ball` (load only) | Not separable | **`0/32`** (`32` misses) | — | `in=32/32`, `out=0/32` |

*(Note: K.5-masked `0/32` denotes **zero strict ranking wins** because `Model.visual(..., enabled=False)` returns all `0.0` ties; task-level selection under masking depends on tie-breaking and physical probing.)*

### 1.3 Episode Decision-Time Consequence (Zero Privileged Referent Labels)
- **Before contact:** `Model.visual(..., enabled=True)` separates **`key`-shaped vs. `ball`-shaped** objects (`32/32`). Raw `feat_32d` is NEVER routed to any other decision path inside `src/phase_k8_core/`; only K.5's scalar `Model.visual` output enters the core.
- **After pickup:** Because `light_key`, `heavy_key`, and `fixed_key` are not visually separable pre-contact, the agent (and Stage 0 oracle) picks up a key-shaped candidate and inspects `carried_load ∈ Model.interval()` (`[0.798819, 1.263738]`), dropping it on the floor (`FLOOR_DROP`, reversible probe) if the weight class disagrees, or refuting it if pickup fails (`fixed_key`).

---

## 2. Executable Raw-Trace Boundary, Scorer Semantics & Event Identifiability

### 2.1 Exact Observation Encoding & Trace Format
Every R2 episode produces a raw trace `obs_0, action_0, obs_1, ..., action_{T-1}, obs_T, solved` where each `obs_t` contains:
- `ids: int64[N_ent]` — opaque permuted entity IDs (`ids[0]` = agent/focal, `ids[1]` = recipient, `ids[2..]` = room objects); **row `i` of `feat_32d[i]` corresponds 1-to-1 to `ids[i]`** (exact K.5 `PerceptionObs` convention; zero scorer class labels).
- `obs_acts: int64[A, 3]` — **shuffled** opaque action rows `[opaque_action_id, target_entity_id, is_done]`:
  - Entity-selecting pickups (`ACT_PICK(obj_slot)`): each room object `ids[2 + obj_slot]` has a dedicated opaque action ID paired 1-to-1 with `target_entity_id = ids[2 + obj_slot]`, so the emitted action-ID sequence uniquely identifies every picked entity (any changed referent immediately produces a trace mismatch).
  - Non-entity actuators (`target_entity_id = 0`): `ACT_MOVE_RECIP` (`at_recip -> 1`), `ACT_MOVE_FLOOR` (`at_recip -> 0`), `ACT_DROP` (**same actuator** for deposit, floor drop, and empty drop; `DEPOSIT`/`FLOOR_DROP`/`EMPTY_DROP_AT_RECIP`/`EMPTY_TOUCH_RECIP` are scorer annotations only), `ACT_TOUCH_RECIP`, `ACT_COMMIT` (observable clause-commitment action recording `(COMMIT_PICK, carried_entity_class)` into `clause_events`; reversible weighing probes do NOT emit `ACT_COMMIT`), and `ACT_DONE` (`is_done = 1`).
- `obs_disc: int64[K, 3]` — opaque `[entity_id, attr_key, attr_val]` rows:
  - `[focal_id, k_exec, exec_code]` (`obs_disc[0, 2]` at `t = 0` supplies `no_exec_code`);
  - `[focal_id, k_at_recip, at_recip_code]` (2 permuted opaque codes indicating whether the agent is at the recipient);
  - `[recip_id, k_recip_tog, recip_tog_code]` (2 permuted opaque codes toggling whenever a deposit or empty-recipient touch occurs).
- `edges: int64[E, 3]` — opaque `[src_eid, dst_eid, k_adj]` symmetric adjacency pairs between object entity IDs in `ids`.
- `carried_load: float64` — **`NaN` when empty-handed**, finite positive mass (`~1.0` light, `~4.0` heavy) when carrying an object.
- `feat_32d: float64[N_ent, 32]` — passed exclusively to frozen K.5 `Model.visual`.
- **Terminal feedback (`t = T` only):** single binary bit `solved ∈ {0, 1}`. Zero `hidden_box_count`, zero per-step event labels, zero class IDs.

### 2.2 Competing Event Rules (`NaN`-Consistent Release Predicate) & Scripted `E1–E4` Calibration
Define the numeric release predicate consistently with `NaN` empty hands:
- `released(t)` $\iff$ `np.isfinite(carried_load_t) and not np.isfinite(carried_load_{t+1})`
- `recip_changed(t)` $\iff$ `recip_tog_code_{t+1} != recip_tog_code_t` (observed on row `[recip_id, k_recip_tog, *]`)
- `at_recip(t)` $\iff$ `at_recip_code_t != at_recip_code_away`

Four competing numeric event rules for `EVT_INC`:
- `H1`: `released(t)`
- `H2`: `recip_changed(t)`
- `H3`: `(action_t == ACT_DROP) and at_recip(t)`
- `H4` (true deposit rule): `released(t) and recip_changed(t)`

**Worked Numeric Deposit Trace (`t -> t+1` showing exact opaque rows):**
```text
obs_t:   ids = [5000001 (focal), 5000002 (recip), 5000010 (obj0), ...]
         obs_disc = [[5000001, 5000101 (k_exec),      5000201],
                     [5000001, 5000102 (k_at_recip),  5000211 (at_recip)],
                     [5000002, 5000103 (k_recip_tog), 5000220 (tog_0)]]
         carried_load_t = 1.034   (finite -> carrying)
act_t:   4000014  (opaque ACT_DROP — same actuator used for floor drop & empty drop)
obs_t+1: obs_disc = [[5000001, 5000101 (k_exec),      5000202 (succeeded)],
                     [5000001, 5000102 (k_at_recip),  5000211 (at_recip)],
                     [5000002, 5000103 (k_recip_tog), 5000221 (tog_1 <- CHANGED)]]
         carried_load_{t+1} = NaN (empty-handed -> released(t) == True)
Scorer annotation: DEPOSIT -> oracle event = EVENTS[EVT_INC] = [1, 0, 0]
```
*(By contrast, on a `FLOOR_DROP`, `carried_load: 1.034 -> NaN` while `[5000002, 5000103, 5000220]` stays unchanged; on an `EMPTY_DROP_AT_RECIP`, `act_t = 4000014` at `5000211` while `carried_load: NaN -> NaN` and `tog_0` stays unchanged; on an `EMPTY_TOUCH_RECIP`, `carried_load: NaN -> NaN` while `tog_0 -> tog_1` changes.)*

**Scripted `E1–E4` calibration role vs. held-out generalization:**
- During R2 calibration (logged in the ledger), the learner receives **4 scripted calibration trajectories (`E1–E4`)** `(obs_0, action_0, ..., obs_T, solved)` for target `N = 2` (all other success conditions satisfied):
  - `E1` (`[PICK, DEPOSIT, PICK, DEPOSIT, DONE]` $\to$ `solved = 1`),
  - `E2` (`[PICK, FLOOR_DROP, PICK, DEPOSIT, DONE]` $\to$ `solved = 0`, refutes `H1`),
  - `E3` (`[EMPTY_TOUCH_RECIP, PICK, DEPOSIT, DONE]` $\to$ `solved = 0`, refutes `H2`),
  - `E4` (`[EMPTY_DROP_AT_RECIP, PICK, DEPOSIT, DONE]` $\to$ `solved = 0`, refutes `H3`).
- Within `{H1, H2, H3, H4}`, `E1–E4` uniquely identify `H4`. The learned encoder is then evaluated on **24 fresh held-out `r2_deposit_counting` episodes** with varied action orders, lengths, entity IDs, target counts `N ∈ {1, 2, 3}`, and distractor floor-drop / empty-contact positions.

### 2.3 K.6 Integer Readout, 2-Class Event Macro-F1, and Scorer Semantics
- **Frozen K.6 integer readout:** At `t = T` with counter state `v`, `n_hat = int(np.rint(counter_params[4] * v))` (verified against `stop(counter_params, v, n_hat)`).
- **Separate event / count / task scoring (on identical raw traces under oracle vs. learner event encoders):**
  1. `event_macro_f1_2class`: macro-F1 strictly over the two present R2 classes **`{EVT_INC, EVT_NULL}`** (no absent `EVT_DEC` class), plus explicit `EVT_INC` precision/recall and **exact event-sequence match rate**;
  2. `final_count_exact_accuracy`: `int(n_hat == scorer_physical_deposits)` across all `24` counting episodes;
  3. `task_success_rate`: `solved == 1`.
- **Reversible probes vs. expensive errors:**
  - **Allowed reversible probe (`0` expensive errors):** Picking up a candidate object to weigh it via `Model.interval()` and dropping it on the **floor** (`at_recip == False`, `FLOOR_DROP`).
  - **Expensive errors (`0` allowed for Stage 0 oracle):** (a) Depositing (`DEPOSIT`, `at_recip == True`) an object that does **not** match the requested target class/constraint; (b) emitting `DONE` while holding a wrong object on a `pick X` command.
  - **`pick X` scoring:** Judged at **`DONE`** (agent holds an object satisfying `X` AND `expensive_errors == 0`).
  - **Physical vs. requested deposits:** On `put N X`, `physical_deposits` counts every `DEPOSIT` transition (what K.6 counts), whereas `valid_requested_deposits` counts only deposits matching `X`. If the agent deposits 1 wrong object + 1 right object for `put 2 light key`, `physical_deposits = 2`, `valid_requested_deposits = 1`, `expensive_errors = 1`, and `solved = 0`.
- **Ordered chained-command scorer (`r2_chained_commands`):** Each `ACT_COMMIT` appends `COMMIT_PICK(carried_class)` and each valid deposit clause completion appends `DEPOSIT_CLAUSE(obj_class, N)` to `clause_events`. Example with **100% identical final state** (`held = NaN`, `light_ball` on floor, `heavy_key` deposited, `physical_deposits = 1`):
  - Command: *"pick light ball then put 1 heavy key"* (`target_clause_events = [COMMIT_PICK(light_ball), DEPOSIT_CLAUSE(heavy_key, 1)]`).
  - **Accepted trace:** `[PICK(light_ball), ACT_COMMIT, MOVE_FLOOR, ACT_DROP (floor return), PICK(heavy_key), MOVE_RECIP, ACT_DROP (DEPOSIT heavy_key), ACT_DONE]` $\implies$ `clause_events == [COMMIT_PICK(light_ball), DEPOSIT_CLAUSE(heavy_key, 1)]` $\implies$ **`solved = 1`**.
  - **Rejected trace (identical final held object, placements, and deposit count `1`):** `[PICK(heavy_key), MOVE_RECIP, ACT_DROP (DEPOSIT heavy_key), MOVE_FLOOR, PICK(light_ball), ACT_COMMIT, ACT_DROP (floor return), ACT_DONE]` $\implies$ `clause_events == [DEPOSIT_CLAUSE(heavy_key, 1), COMMIT_PICK(light_ball)]` $\implies$ **`solved = 0`**.

---

## 3. Fixed-Room Landmark Pair (Already-Probed Landmarks), `T2` Exposure, and Real Reader Bridge

### 3.1 Worked Fixed-Room Landmark Pair (Using Already-Probed `light_ball` vs. `heavy_key`)
Every landmark distinction in `r2_spatial_language_pairs` uses **only contrasts already verified `32/32` in the K.5 capability probe (§1.2)**:
- **Fixed room (`obs_0` identical across both pair members):**
  - `ids = [5000001 (focal), 5000002 (recip), 5000010 (K_1: light_key), 5000011 (K_2: light_key), 5000012 (L_1: light_ball), 5000013 (L_2: heavy_key)]` (entity IDs shuffled per pair; `feat_32d[i]` aligns 1-to-1 with `ids[i]`).
  - `edges = [[5000010, 5000012, k_adj], [5000012, 5000010, k_adj], [5000011, 5000013, k_adj], [5000013, 5000011, k_adj]]` (`K_1` adjacent to `L_1 (light_ball)`; `K_2` adjacent to `L_2 (heavy_key)`).
- **How Stage 0 oracle solves both members using ONLY declared K.5 outputs:**
  1. `Model.visual(feat_32d[2:], enabled=True)` yields `[+0.95 (K_1), +0.95 (K_2), +0.30 (L_1), +0.97 (L_2)]` $\implies$ uniquely identifies `L_1 = 5000012 (light_ball)` pre-contact (`32/32`).
  2. Reversible pickup/weigh/floor-drop of key-shaped objects against `Model.interval()` (`[0.7988, 1.2637]`) yields `[1.01 (in), 0.99 (in), 4.02 (outlier)]` $\implies$ uniquely identifies `L_2 = 5000013 (heavy_key)` and `{K_1, K_2}` (`light_key`) (`32/32`).
  3. Joining `edges` on `ids` identifies `K_1 = 5000010` (adjacent to `light_ball`) vs. `K_2 = 5000011` (adjacent to `heavy_key`).
- **Pair members (shared serialization permutation, reset policy/RNG, no feedback between members):**
  - Member 1: *"pick light key next to light ball"* $\implies$ accepted target = `{5000010}`.
  - Member 2: *"pick light key next to heavy key"* $\implies$ accepted target = `{5000011}`.
- **Honest capability label & control (`landmark_blind_baseline`):** This pair tests **landmark-conditioned referent selection** (varying the landmark while `next_to` stays constant; it does not claim preposition grounding). Masking `prep_lemma_id`, `prep_arg_mention`, and unreferenced landmark mentions yields **verified byte-identical policy inputs** across Member 1 and Member 2 with disjoint targets $\implies$ strictly **`0/12`** both-correct.

### 3.2 Frozen `T2` Training Exposure, R1 Checkpoint Loading & Namespace Preservation
- **Initialization & namespace preservation:** Loads the seed's pinned `feedback_ordered` R1 `K801` checkpoint (`runs/phase_k8/artifacts/r1_seed843_ordered.k801` on `843`, SHA-256 `aa9c9ced497f88563c897838b1c75f0323b21897b9fed0aab05be90184608d9a`). World R2 reuses `K8Run(seed).lexicon` directly (slots `0..15` $\to$ IDs `101..116`, preserving the exact R1 numeral `1..3` and connective `then`/`after` IDs in `vocab_ids`, and adding `LEX_NEXT_TO = 16` $\to$ `117` plus fresh unseen nonce IDs `>= 901`; `max |Δθ_k5| = 0.0`, `max |Δθ_cnt| = 0.0`).
- **`T2` training multiset (`36` episodes, `R_max = 12` retries/episode, `MAX_STEPS = 64`, terminal `solved` bit only):**
  - `12` single-clause `pick` (`4` each of `light_key`, `heavy_key`, `light_ball`),
  - `12` single-clause `put` (`N ∈ {1, 2}` across all 3 classes + `N = 3` **only** on `light_key`, holding out `N = 3` on `heavy_key`/`light_ball`),
  - `6` scope-local negation `pick` (`polarity_flag = -1`),
  - `6` landmark-conditioned `pick` (`next_to` `light_ball` / `heavy_key`).
- **Evaluation:** Strictly frozen (`0` updates, `0` retries) on all strata.

### 3.3 Evaluation Strata, Matched K.5-Masked Ablation, and Real `ReadingSense v1` Bridge
- **`r2_object_grounding`** (`24` eps)
- **`r2_deposit_counting`** (`24` eps — scored separately on 2-class `{EVT_INC, EVT_NULL}` macro-F1, exact-sequence match, exact final count vs. scorer `physical_deposits`, and task success)
- **`r2_negation_pairs`** (`12` pairs = `24` eps; pair-shared permutation, reset policy/RNG, no feedback; `polarity_blind_baseline` = `0/12`)
- **`r2_spatial_room_pairs`** (`12` pairs = `24` eps; fixed utterance, swapping which identical `light_key` is adjacent to `light_ball`)
- **`r2_spatial_language_pairs`** (`12` pairs = `24` eps; fixed room, `light_ball` vs. `heavy_key` landmarks; `landmark_blind_baseline` = `0/12`)
- **`r2_chained_commands`** (`16` eps; `k = 2, 3` ordered clause-completion scoring)
- **Matched K.5-masked ablation:** Evaluates the **exact same trained `K801` policy** twice on `r2_object_grounding` + `r2_deposit_counting` with **only `Model.visual(..., enabled=False)` toggled** (raw `feat_32d` never exposed to any other path), reporting **both task success AND wrong-shape pickup probes**.
- **Real `ReadingSense v1` bridge (`24` frozen English items + `12` controlled nonce trials):**
  - **`24` frozen English episodes** (`ReadingSense v1` $\to$ [k8_numeric_parseslate.py](../experiments/k8_numeric_parseslate.py) $\to$ frozen `src/phase_k8_core/`): coverage is checked against the **complete grounded reading** (predicate, head noun, modifier, numeral, polarity, landmark attachment, and binary discourse tree). Required `G-K8-2` thresholds (closing the denominator loophole; `0` coverage = explicit FAIL):
    - `covered_english_items >= 18/24`,
    - `execution_accuracy_given_coverage >= 0.90`, AND
    - `end_to_end_english_accuracy >= 18/24` (projection failures counted in `/24` denominator),
    plus `0.0` drift on equivalent-frontend swap and `0` per-fixture trace mismatches on bijective renaming.
  - **`12` nonce-word acquisition trials (`>= 10/12` gate):** Evaluated on **controlled `Numeric ParseSlate` slates** (isolating lexical acquisition from `ReadingSense v1` parser coverage, while a separate real-reader nonce check verifies `ReadingSense v1` assigns fresh IDs `> v_known` and preserves topology). Each trial **resets to the exact same pre-teaching `K801` checkpoint**, introduces `1` unseen nonce lemma (`>= 901`), provides `B_nonce = 2` feedback-only teaching episodes, freezes the core (`0` updates, `0` retries), and scores `1` held-out test episode.

---

## 4. Separate R2 Readiness Gate on Seed `843` (Before Touching Dev Seeds `844–847`)

Development seeds `844–847` remain untouched until ALL checks pass on `843` (two-bug-fix limit on Stage 0, Stage 1, and Stage 2). Seeds `848–853` remain reserved.

1. **Startup & Artifact Gate (`G-K8-2-PRE`):** R2 unit tests pass; `src/phase_k8_core/` static audit = `0` violations; K.5 SHA-256 = `5e30e3a6683415cb...` (`max |Δθ_k5| = 0.0`); K.6 SHA-256 = `9649a1f9c3a60a8f...` (`21/21` probes, `max |Δθ_cnt| = 0.0`); `E1–E4` unit test refutes `H1/H2/H3` and selects `H4`.
2. **Stage 0 Zero-Privilege Oracle (`G-K8-2-S0` on `843`):** `24/24` object grounding, `24/24` deposit counting (`1.000` 2-class event macro-F1, `24/24` exact count), `12/12` negation pairs, `12/12` spatial room pairs, `12/12` spatial language pairs, `16/16` chained commands, `0` expensive errors.
3. **Stage 1 Controls (`G-K8-2-S1` on `843`):** `landmark_blind_baseline` = **`0/12`** on `r2_spatial_language_pairs` (verified byte-identical masked inputs); `polarity_blind_baseline` = **`0/12`** on `r2_negation_pairs` (verified byte-identical masked inputs); `H1/H2/H3` refuted on `E2/E3/E4`.
4. **Stage 2 Agent Gate (`G-K8-2` on `843`):**
   - `K801` round-trip exact (`< 32 KiB`), `0` per-fixture `(chosen_alt, emitted_action_ids)` mismatches under reload / bijective renaming / `obs_acts` row permutation;
   - `r2_object_grounding`: `>= 23/24`;
   - `r2_deposit_counting`: `>= 23/24` task success, `>= 23/24` exact final count, `>= 0.98` 2-class `{EVT_INC, EVT_NULL}` event macro-F1;
   - `r2_negation_pairs`: `>= 11/12`; `r2_spatial_room_pairs`: `>= 11/12`; `r2_spatial_language_pairs`: `>= 11/12`; `r2_chained_commands`: `>= 15/16`;
   - `r2_real_reader_bridge`: `covered_english_items >= 18/24` (`0` = FAIL), `execution_accuracy_given_coverage >= 0.90`, `end_to_end_english_accuracy >= 18/24` (`0.0` equivalent-frontend drift, `0` renaming trace mismatches) AND `>= 10/12` on controlled few-shot nonce acquisition (`B_nonce = 2`, reset per trial);
   - **Matched K.5-masked ablation (required `G-K8-2` pass condition):** With `Model.visual(..., enabled=False)` on the same trained `K801` policy, K.5-active (`enabled=True`) MUST incur **strictly fewer wrong-shape pickup probes** than K.5-masked (`enabled=False`) while passing grounding (`>= 23/24`) and counting (`>= 23/24`), with both task success and probe counts reported side-by-side.

---

## 5. Computation & Storage Reporting

- **Separate storage footprints in `r2-gate-<seed>.json`:** Frozen `ReadingSense v1` (`9,075,464 B`, `1,650,300` params); reconstructed K.5 checkpoint (`3,936,288 B` total / `284 B` `Model`); frozen K.6 counter (`40 B`); `src/phase_k8_core/` `K801` checkpoint (`< 32 KiB`).
- **Theoretical complexity:** $O(N_{\text{obj}} \cdot D)$ per K.5 visual call ($D = 32$); $O(L)$ per episode for event encoding + K.6 `advance`; $O(F + E)$ for tree decoding; $O(|H| \cdot L)$ for `E1–E4` event-encoder hypothesis selection ($|H| = 4$).
- **Receipts:** Deterministic scientific (`runs/phase_k8/r2-baseline-<seed>.json`, `runs/phase_k8/r2-gate-<seed>.json`) strictly separated from nondeterministic timing (`*-runtime.json`) and process ledger (`runs/phase_k8/cost-ledger.jsonl`).
