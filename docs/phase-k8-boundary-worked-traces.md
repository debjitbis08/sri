# Phase K.8 | Worked Boundary Traces (Pre-Contract Design Deliverable)

**Date** 2026-12-10 (Revised following third pre-freeze review and live adapter projection check).
**Status** Pre-freeze design audit accompanying [phase-k8-proposal.md](phase-k8-proposal.md) and [phase-k8-r1-world-gate-contract.md](phase-k8-r1-world-gate-contract.md).
**Pre-freeze adapter projection receipt:**
- Deterministic scientific receipt (zero elapsed seconds, byte-reproducible): [pre-freeze-projection-probe.json](../runs/phase_k8/pre-freeze-projection-probe.json)
- Runtime receipt: [pre-freeze-projection-probe-runtime.json](../runs/phase_k8/pre-freeze-projection-probe-runtime.json)
- Ledger entry: `pre-freeze-adapter-projection-check-v2` (`2.515 s`) in [cost-ledger.jsonl](../runs/phase_k8/cost-ledger.jsonl) via [k8_numeric_parseslate.py](../experiments/k8_numeric_parseslate.py).

---

## Shared Perimeter `LemmaTable` (Frozen, Frontend-Agnostic)

The perimeter owns a single monotonic `LemmaTable` (`0` = empty/pad; `1..V_known` = known opaque IDs; unseen lemmas receive fresh IDs `> V_known`). In the traces below, suppose the active `LemmaTable` assigns:

| Lemma | Opaque ID (`int64`) | Role (NOT passed to core) |
|---|---:|---|
| `<pad>` | `0` | pad |
| `forward` / `advance` | `11` | R1 action verb (`FWD`) |
| `turn_left` / `rotate_left` | `12` | R1 action verb (`TL`) |
| `turn_right` / `rotate_right` | `13` | R1 action verb (`TR`) |
| `one` / `1` | `21` | numeral `1` |
| `two` / `2` | `22` | numeral `2` |
| `then` | `31` | discourse connective (`SEQ_FWD`, learned) |
| `after` | `32` | discourse connective (`SEQ_REV`, learned) |
| `pick` | `41` | R2 verb |
| `put` | `42` | R2 verb |
| `key` | `51` | R2 noun |
| `ball` | `52` | R2 noun (landmark 1) |
| `box` | `53` | R2 noun (landmark 2) |
| `light` | `61` | R2 modifier |
| `heavy` | `62` | R2 modifier |
| `next_to` | `71` | R2 spatial preposition |
| `dax` (unseen nonce) | `901` | fresh unseen ID (`> V_known`) |

The core (`src/phase_k8_core/`) sees **only** `int64` IDs—never strings, never category tags.

---

## Trace A — Nested R1 Minimal Pair (`A then (B after C)` vs. `(A then B) after C`)

### A.1 Scorer Disjointness Criterion & Pair Setup
- **Nested-pair invariant (frozen):** A nested minimal pair `(M_1, M_2)` is valid iff:
  1. Both members are **solvable** (feasible without wall collisions) in the shared pair room; and
  2. Their expanded, observable event sequences accepted by the scorer (`target_events`) are **strictly disjoint** (`target_events(M_1) != target_events(M_2)`).
  *(Distinct final poses are NOT required.)*
- **Concrete pair:** Leaf `A = (TL, 1)` `[12, 21]`, Leaf `B = (TR, 1)` `[13, 21]`, Leaf `C = (FWD, 1)` `[11, 21]`.
  - **Member 1 (`A then (B after C)`):** `target_events = [TL, FWD, TR]`.
  - **Member 2 (`(A then B) after C`):** `target_events = [FWD, TL, TR]`.
  - Both are solvable in the open room; `[TL, FWD, TR] != [FWD, TL, TR]`.

### A.2 Contract-Conforming `Numeric ParseSlate` Arrays (Populated-Row Excerpts)
Full array shapes conform strictly to [phase-k8-r1-world-gate-contract.md](phase-k8-r1-world-gate-contract.md) §1.1:
- `mentions`: `(K_ALT=2, M_MAX=8, 6) int64`
- `frames`: `(K_ALT=2, F_MAX=8, 7) int64`
- `discourse_edges`: `(K_ALT=2, E_MAX=8, 4) int64`
- `root_node_id`: `(K_ALT=2,) int64` = `[4, 0]`
- `alt_valid`: `(K_ALT=2,) uint8` = `[1, 0]`
- `tag_margin`: `float64` = `0.82`
- `projection_status`: `int64` = `0 (OK)`

**Padding, invalid-slot, and ID-reference invariants (enforced by `validate_numeric_parseslate`):**
- All unused rows in slot `k = 0` (`mentions[0, 3:8]`, `frames[0, 3:8]`, `discourse_edges[0, 2:8]`) are **strictly zero-filled**.
- Because `alt_valid[1] == 0`, **every entry in slot `k = 1`** (`mentions[1]`, `frames[1]`, `discourse_edges[1]`, `root_node_id[1]`) is **strictly zero-filled**.
- Every non-zero `arg0_mention`, `arg1_mention`, `prep_arg_mention` references a populated `mention_id` in `mentions[k, :, 0]`; every non-zero `left_child_id`, `right_child_id`, and `root_node_id[k]` references a populated leaf `frame_id` or internal `parent_node_id` in slot `k`.

Within the pair, **both members reuse the exact same `mentions` and `frames` row permutation and node-ID assignment** (`A = 7, B = 2, C = 9`, internal `N_inner = 5, N_root = 4`), policy state is reset between members, and no feedback is delivered between members.

**Populated rows of slot `k = 0`:**
- **`mentions[0, 0:3, :]`** *(rows `3..7` all zeros; identical bytes on Member 1 and Member 2)*:
  ```text
  [mention_id, head_lemma_id, mod_lemma_id, num_lemma_id, polarity_flag, coref_group]
  [1,          0,             0,            21 (1),       +1,            0]
  [2,          0,             0,            21 (1),       +1,            0]
  [3,          0,             0,            21 (1),       +1,            0]
  ```
- **`frames[0, 0:3, :]`** *(rows `3..7` all zeros; identical shuffled bytes on Member 1 and Member 2)*:
  ```text
  [frame_id, pred_lemma_id, arg0_mention, arg1_mention, prep_lemma_id, prep_arg_mention, polarity_flag]
  [9,        11 (FWD),      0,            3 (num=1),    0,             0,                +1]  # Leaf C
  [7,        12 (TL),       0,            1 (num=1),    0,             0,                +1]  # Leaf A
  [2,        13 (TR),       0,            2 (num=1),    0,             0,                +1]  # Leaf B
  ```
- **`discourse_edges[0, 0:2, :]`** *(rows `2..7` all zeros)*:
  - **Member 1 (`A then (B after C)`):** `[[4, 7, 5, 31], [5, 2, 9, 32]]`
  - **Member 2 (`(A then B) after C`):** `[[4, 5, 9, 32], [5, 7, 2, 31]]`
- **Negative control (`bag_of_leaf_frames_baseline`):** Zeroes `discourse_edges`. On `(M_1, M_2)`, its entire input `(obs_0, mentions, frames)` is **byte-identical** while `target_events(M_1) != target_events(M_2)` $\implies$ strictly **`0.000`** both-correct.

---

## Trace B — R1 Syntactic Ambiguity Minimal Pair (Identical Lexical Leaves, Shuffled Actions, Opaque K.7 Observations)

### B.1 Ambiguity-Pair Invariant & Identical Lexical Leaves
Unlike Trace A, Trace B uses **two different worlds `(W_0, W_1)`** with the **exact same `Numeric ParseSlate` candidate arrays**:
- **Ambiguity-pair invariant (frozen):**
  1. `mentions`, `frames`, `discourse_edges`, `root_node_id`, `alt_valid = [1, 1]`, and `tag_margin` are **byte-identical** across `W_0` and `W_1`;
  2. In `W_0`, **exactly one** candidate is feasible (`alt 0` or `alt 1`), and in `W_1`, **only the other** candidate is feasible (feasible index flips across the pair);
  3. Across all 16 pairs, feasible `alt 0` vs. `alt 1` is balanced 50/50.
- **Populated candidate trees (same `mentions` and `frames` from Trace A in both `k = 0` and `k = 1`):**
  - `alt 0` (`A then (B after C)`): `discourse_edges[0, 0:2] = [[4, 7, 5, 31], [5, 2, 9, 32]]` $\implies$ `[TL, FWD, TR]` (starting facing North, requires **West cell open**).
  - `alt 1` (`(A then B) after C`): `discourse_edges[1, 0:2] = [[4, 5, 9, 32], [5, 7, 2, 31]]` $\implies$ `[FWD, TL, TR]` (starting facing North, requires **North cell open**).
  - `root_node_id = [4, 4]`, `alt_valid = [1, 1]`, scalar `tag_margin = 0.020`, `projection_status = 1 (OK_AMBIGUOUS)`.

### B.2 Actual Opaque Observations (`obs_disc`, Shuffled `obs_acts`, and Reset `no_exec_code`)
- **Shuffled `obs_acts` rows:** Unlike K.7's canonical-order `obs_acts`, World R1 **shuffles `obs_acts` rows independently of canonical action meaning** on every seed (and unit-tests identical behavior under row permutation) so row index `0` cannot identify `FWD`.
  ```text
  obs_acts (shuffled example) = [[4000013, 0, 0], [4000015, 0, 1 (DONE)], [4000010, 0, 0], ...]
  ```
- **How `no_exec_code` is obtained (zero privileged schema access):** At reset (`t = 0`), `last_succeeded = 0` by World R1 definition, so `obs_disc[0, 2]` **directly supplies `no_exec_code`** (`4000204`) to both the oracle and the learner. Neither reads `sc.exec_codes[0]` from simulator internals.
- **Opaque wall-pattern rows at `t = 0`:**
  - **World `W_0` (North blocked, West open; `wall_bits = 0b0001`):**
    ```text
    obs_disc = [[4000001, 4000112, 4000204],   # k_exec = no_exec_code (reset reference)
                [4000001, 4000105, 4000307]]   # k_local = local_codes[1]
    ```
  - **World `W_1` (North open, West blocked; `wall_bits = 0b1000`):**
    ```text
    obs_disc = [[4000001, 4000112, 4000204],
                [4000001, 4000105, 4000314]]   # k_local = local_codes[8]
    ```

### B.3 Deterministic Calibration Coverage & Pre-Motion Commitment
- **Guaranteed calibration coverage (enforced by contract assertion):** The embodied kinematic calibration phase is constructed deterministically so that **every `(local_code, opaque_action_id)` transition queried by either candidate on any ambiguity fixture** (specifically: `(local_code_0, act_FWD)`, `(local_code_0, act_TL)`, `(T_turn(local_code_0, act_TL), act_FWD)`, and symmetric rotations) is explicitly observed at least once during calibration.
- **Decision-time commitment (`t = 0`, before any action):**
  - Agent reads `local_code_0 = obs_disc[1, 2]` and `no_exec_code = obs_disc[0, 2]`, simulates each candidate's prefix via its calibrated `(T_turn, P_exec)` table, and emits `chosen_alt ∈ {0, 1}` **before its first action**.
  - Missing commitment (`chosen_alt = -1`) is scored as a miss (`first_choice = 0`).
  - `both_worlds_correct = 1` iff **both** `first_choice == 1` AND `solved == 1` hold on **both** `W_0` and `W_1`.
  - The 6-action R1 interface has no `LOOK` action, so `sensing_cost = 0` on all R1 ambiguity fixtures.

---

## Trace C — R2 Raw-Trace Event Encoder & Spatial Control (Carry Forward to R2)

### C.1 Complete Matched Episodes Distinguishing the Four-Hypothesis Set `{H1, H2, H3, H4}`
Target command: *"put two light key"* (`N = 2`; all other success conditions satisfied). Four rival numeric event-encoder hypotheses for `EVT_INC`:
- `H1`: `load_t > 0 and load_{t+1} == 0` (`load_dropped`)
- `H2`: `recip_tog_{t+1} != recip_tog_t` (`recip_changed`)
- `H3`: `action_t == ACT_DROP and at_recipient_t == 1` (`ACT_DROP & at_recipient`)
- `H4`: `load_t > 0 and load_{t+1} == 0 and recip_tog_{t+1} != recip_tog_t` (`load_dropped & recip_changed`)

| Episode | Complete Step Sequence (final obs = `at_recipient=1, load=0.0`, then `DONE`) | Scorer True Count | Terminal `solved` | `H1` Count / `stop(2)` | `H2` Count / `stop(2)` | `H3` Count / `stop(2)` | `H4` Count / `stop(2)` | Refuted |
|---|---|---:|---:|---|---|---|---|---|
| **E1** | `[PICK(lk), DEPOSIT(lk), PICK(lk), DEPOSIT(lk), DONE]` | `2` | `1` | `2 / True` | `2 / True` | `2 / True` | `2 / True` | *(anchor)* |
| **E2** | `[PICK(lk), FLOOR_DROP(lk), PICK(lk), DEPOSIT(lk), DONE]` | `1` | `0` | **`2 / True` (ERR)** | `1 / False` | `1 / False` | `1 / False` | **`H1`** |
| **E3** | `[EMPTY_TOUCH_RECIP, PICK(lk), DEPOSIT(lk), DONE]` | `1` | `0` | `1 / False` | **`2 / True` (ERR)** | `1 / False` | `1 / False` | **`H2`** |
| **E4** | `[EMPTY_DROP_AT_RECIP, PICK(lk), DEPOSIT(lk), DONE]` | `1` | `0` | `1 / False` | `1 / False` | **`2 / True` (ERR)** | `1 / False` | **`H3`** |

Within the four-hypothesis set `{H1, H2, H3, H4}`, `E1–E4` uniquely identify `H4` from terminal `solved` bits alone. Evaluation scores `event_identification_accuracy`, `final_count_exact_accuracy` (decoded K.6 count vs. scorer's true count), and `task_success_rate` separately.

### C.2 R2 Spatial-Relation Pairs
- **Target-to-landmark encoding:** `frames[k, i] = [fid, pred(pick), 0, arg1(key, light), prep(next_to), prep_arg_mention(ball/box, heavy), +1]`.
- **Pair Type 1 (Room-sensitivity swap):** Fixed utterance, two identical `light_key`s + one `heavy_ball`, swapping which key is adjacent to `heavy_ball`.
- **Pair Type 2 (Guaranteed-zero language control):** Fixed room (`K_1` beside `heavy_ball`, `K_2` beside `heavy_box`, identical `obs_0`); vary only which landmark the utterance names. Masking `prep_lemma_id` and `prep_arg_mention` yields byte-identical inputs with disjoint targets `{K_1} ∩ {K_2} = ∅` $\implies$ `0.000` both-correct.

---

## Table D — Observed Pre-Freeze Adapter Projection Check (`ReadingSense v1` $\to$ `Numeric ParseSlate`)

All results below are **observed outputs** from running `experiments/k8_projection_probe.py` + `experiments/k8_numeric_parseslate.py` under `experiments/k8_cost_ledger.py` ([pre-freeze-projection-probe.json](../runs/phase_k8/pre-freeze-projection-probe.json)), with every emitted array passing `validate_numeric_parseslate`. Discourse **topology coverage** and **argument/lexical coverage** are scored separately against independent pre-declared gold specs:

| # | English Input | Independent Gold Spec | Observed Adapter Status | Per-Item Valid | Topology (`alt0`) | Listed Lexical Probes (`alt0`) | Observed Notes (Why Pass / Fail) |
|---|---|---|---|---|---|---|---|
| 1 | *"advance one step"* | `OK`, `LEAF`, `pred=[advance]`, `arg1.num=one` | `OK` | **Pass** | **Pass** | **Fail** | `ReadingSense v1` left `arg1_mention=None` (`step` parsed as `npadvmod`, not `dobj`) |
| 2 | *"advance one step and then rotate left"* | `OK`, `then(LEAF, LEAF)`, `pred=[advance, rotate]`, `arg1.num=one` | `OK` | **Pass** | **Pass** | **Fail** | Topology exact; `arg1_mention=None` on `advance` and `left` dropped |
| 3 | *"rotate left after you advance two steps"* | `OK`, `after(LEAF, LEAF)`, `pred=[rotate, advance]`, `arg1.num=two` | `OK` | **Pass** | **Pass** | **Fail** | Topology exact; `ReadingSense v1` mis-tagged `left` as verb `leave` |
| 4a | *"rotate left and then rotate right after you advance one step"* | `OK`, acceptable set `{then(L, after(L, L)), after(then(L, L), L)}`, `pred=[rotate, rotate, advance]`, `arg1.num=one` | `OK` | **Pass** | **Pass** | **Fail** | Right-nested topology in acceptable set; `arg1_mention=None` on `advance` |
| 4b | *"after you advance one step, rotate left and then rotate right"* | `OK`, unambiguous `after(then(L, L), L)`, `pred=[advance, rotate, rotate]`, `arg1.num=one` | `OK` | **Pass** | **Pass** | **Pass*** | Exact topology (`advcl` over `conj`) and listed probes (`pred`, `arg1.num=one`); *note: does NOT preserve `left` vs. `right` direction* |
| 5 | *"grab the light key in the corner with the ball"* | `OK_AMBIGUOUS`, `LEAF`, `pred=[grab]`, `alt0/alt1` cover PP attachment | `OK` (`alt_valid=[1,0]`) | **Pass** | **Pass** | **Pass** | `alt 1` marked **invalid** (`pp_alt_candidate_covered=False`, `unrep_alts=2`): single-prep slot cannot faithfully represent two PPs without corrupting them |
| 6 | *"pick the light key and drop it in the box"* | **Expected rejection:** `UNSUPPORTED_CONSTRUCTION` | `UNSUPPORTED_CONSTRUCTION` | **Pass** | *(reject)* | *(reject)* | **Expected rejection passed** (`it` has `is_pronoun=True, coref_candidates=(0,)`) |
| 7 | *"put three dax in the blicket after you grab the wug"* | `OK`, `after(L, L)`, `pred=[put, grab]`, unseen `{dax, blicket, wug}` | `OK` (`alt_valid=[1,0]`) | **Pass** | **Pass** | **Pass** | Exact topology, predicates, and 3 unseen nonce IDs `> v_known`; `alt 1` marked **invalid** (`unrep_alts=1`) rather than corrupting `in(blicket)` into `in(dax)` |
| 8 | *"move forward once then turn left once"* | `OK`, `then(L, L)`, `pred=[move, turn]` | `UNSUPPORTED_GRAPH` | **Pass** | **Fail** | **Fail** | Disconnected 2-frame forest (0 `discourse_edges`); cleanly rejected & counted in denominator |

**Observed Pre-Freeze Summary (`pre-freeze-projection-probe.json`):**
- Supported items (`8` total): **Topology `alt 0` exact = `7/8`**, **Topology `any_alt` = `7/8`**, **Passing listed lexical probes (`alt 0` and `any_alt`) = `3/8`** *(noting Item 4b checks selected predicates/numeral without preserving `left` vs. `right`)*.
- PP-attachment alternative coverage on Item 5: **`False`** (`alt 1` honestly marked invalid; `unrep_alts=2`).
- Expected rejection items (`1` total): **`1/1`** passed.
- Per-item structural validation (`validate_numeric_parseslate` on every emitted slate, including rejected ones, checking single rooted binary tree reaching every populated node exactly once): **`9/9`** passed (`0` errors).
