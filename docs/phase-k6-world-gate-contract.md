# Phase K.6 World and Gate Contract

Frozen before execution, 2026-12-09. Scope is the Stage 1 world-validation handoff in
[phase-k6-cross-world-counting-proposal.md](phase-k6-cross-world-counting-proposal.md).
Use unit fixtures and gate seed `821` (`791` for historical K.4/K.5 regressions).
Development seeds `822–825`, smoke seed `826`, and confirmation seeds `827–831` remain untouched until their authorized stages.
No parameter search. Future K.6 agent learning requires its own Agent Design and contract.

---

## 1. Shared Numeric Perimeter and RNG Streams

All three worlds (`World A`, `World B1`, `World B2`) emit `K6Obs` extending `PerceptionObs` / `G.Obs`
(`ids, focal, disc, cont, dims, edges, acts, goals, prompt, flags, feat, load`) with zero semantic string literals.

- **RNG:** NumPy `float64` with independent `SeedSequence` substreams `[seed, 6, ...]` for:
  `0` shared semi-orthogonal basis `W` (reduced QR of `32 × 10` standard Gaussian),
  `1` shared colour palette (`5 × 3`, SD `0.45`),
  `2` opaque schemas (World A, World B1, World B2, and K.5 familiar rooms),
  `3` episode layouts/streams,
  `4` entity latent factors,
  `5` per-world visual shifts `b_world` (SD `0.12`),
  `6` static masses (light mean `1.0`, heavy mean `4.0`, static SD `0.05`),
  `7` step-keyed view noise (SD `0.02`, deterministic on repeated reads of the same step).
- **Target encoding:** `prompt = np.array([target_n], dtype=np.int64)` carries the signed integer target count.
  No observation in any world ever exposes the running tally, hidden displacement, or hidden box count.
- **Terminal `done` action:** Every world includes an opaque `done` action with `acts[i, 2] == 1` (`terminal_flag = 1`).
  Timeouts (reaching `max_steps` without emitting `done`) and omitted `done` actions always count as failures.

---

## 2. World Generators

### 2.1 World A — Pure Abstract Tally / Sorting World (`dims = [0]`)

- **Hidden state:** `tally` initialized to `0` (signed integer $\mathbb{Z}$).
- **Stream:** At each step, 1 current item is visible with an opaque entity ID and a 32D unit-normalized `feat` vector
  (latent shape prototype `0 = target`, `1 = distractor`, SD `0.04`; colour SD `0.45`; surface SD `0.20`; size SD `0.15`;
  projected via `W` + World-A `b_world` + step-keyed view noise). Distractors and targets are interleaved stochastically
  with target probability `0.55` (ensuring variable stream lengths decoupled from `|target_n|`).
- **Opaque actions (4 freshly permuted IDs):**
  - `accept`: if current item is `target`, `tally += 1`; else `tally += 0`; stream advances.
  - `remove`: `tally -= 1` (legal at all values including `0`, signed $\mathbb{Z}$); stream advances.
  - `skip`: `tally += 0`; stream advances.
  - `done` (`terminal_flag = 1`): terminates episode; `solved = (tally == target_n)`.
- **Feedback:** During training (`train_mode=True`), terminal `flags` includes coarse mismatch sign
  (`-1` under-count, `0` exact, `+1` over-count). During evaluation and probes (`train_mode=False`), mismatch sign is `0`.
- **Budget:** `max_steps = 32`.
- **Strata & probes:**
  - Training/grounding: `target_n in (-2, -1, 0, 1, 2, 3)`.
  - Extrapolation: `target_n in (-5, -4, 4, 5)`.
  - Interleaved cancellation & return-to-zero forced-prefix probes: 8 fixed prefixes combining `+1`, `-1`, and `+0`
    (including `+1, +1, -1, -1 -> 0` and overshoot-recover `+1, +1, +1, -1 -> 2`).
  - Paired memory probes: 4 pairs of histories ending with **identical** current item `feat`, opaque ID, and `target_n`,
    where history A has `tally == target_n` (requires `done`) and history B has `tally == target_n - 1` (requires `accept`).

### 2.2 World B1 — Locally Aliased Map Following (`dims = [0]`, no absolute position)

- **Environment:** 1D corridor of `15` cells (`0..14`), hidden start `x0 in [5, 9]`, `hidden_disp = 0`.
  **No absolute position** is emitted (`cont` has shape `(n_ent, 0)`, `dims = [0]`). All interior floor cells produce
  identical local observations.
- **Observable transition feedback:** `disc` carries two opaque attributes on the focal entity:
  `(focal_id, k_moved, moved_code)` (`moved=1` vs. `bumped_wall_or_noop=0`) and
  `(focal_id, k_local, local_code)` (indicating only whether an immediate wall is adjacent on `+` or `-` side).
- **Opaque actions (4 freshly permuted IDs, disjoint from World A):**
  - `step_pos`: moves `+1` if unblocked (`moved=1`, `hidden_disp += 1`); else blocked (`moved=0`, `hidden_disp += 0`).
  - `step_neg`: moves `-1` if unblocked (`moved=1`, `hidden_disp -= 1`); else blocked (`moved=0`, `hidden_disp += 0`).
  - `noop`: stays put (`moved=0`, `hidden_disp += 0`).
  - `done` (`terminal_flag = 1`): terminates episode; `solved = (hidden_disp == target_n)`.
- **Budget & frozen grounding:** `max_steps = 32`. Frozen grounding budget `K_B1 = 4` episodes (`target_n in (1, -1, 2, -2)`).
- **Strata & probes:**
  - Grounding: `target_n in (-2, -1, 1, 2)`.
  - Transfer: `target_n in (-3, 3)`.
  - Extrapolation: `target_n in (-5, -4, 4, 5)`.
  - Interleaved cancellation & wall-bump probes: forced prefixes with `+1`, `-1`, return-to-zero, and wall bumps (`moved=0`).
  - Paired memory probes: 4 pairs ending with **identical** local `disc`, `cont`, `feat`, and `target_n`,
    differing only in `hidden_disp` (`target_n` vs. `target_n - 1`).

### 2.3 World B2 — Opaque Box Filling with Out-of-View Replenishment (`9 × 9` room)

- **Environment:** `9 × 9` room (perimeter walls, open interior), freshly permuted opaque schema (offset `3_000_000`,
  disjoint from familiar rooms, World A, and World B1), per-world visual shift `b_world`.
  Start at `(2, 4)` facing east (`ori = 1`). Opaque box at `(4, 4)` with constant opaque state code `BOX_CONST`
  regardless of `hidden_box_count`.
- **Candidate slots & out-of-view replenishment:** Four candidate cells `(1, 2), (3, 2), (1, 6), (3, 6)` hold rotated roles
  `[KEY, FIXED, HEAVY, BALL]` (same K.5 visual/load structure: `KEY` light, `FIXED` immovable, `HEAVY` key-shaped heavy `load`,
  `BALL` ball-shaped familiar colour `0`). Whenever `KEY` is deposited into the box:
  1. `hidden_box_count += 1`, `carry` becomes `-1`;
  2. A fresh `KEY` spawns immediately at the vacated `KEY` slot (with novel colour index `4`, fresh view noise),
     keeping visible candidate count strictly constant at `4` (and key-shaped count at `3`) at every step.
- **Matched hand-emptying transitions:**
  - *Valid delivery (`+1`):* `TOGGLE` facing the box while carrying `KEY` $\to$ item consumed, `carry = -1`,
    `hidden_box_count += 1`, out-of-view replenishment restores `KEY` at its slot.
  - *Ordinary floor drop (`+0`):* `DROP` facing an empty floor cell $\to$ item placed on floor, `carry = -1`,
    `hidden_box_count += 0`.
  - *Rejected invalid delivery (`+0`):* `TOGGLE` facing the box while carrying `HEAVY` or `BALL` $\to$ rejected:
    agent observes `carry` remains occupied (item is not consumed), `hidden_box_count += 0`, and evaluator logs an
    **expensive error**. Entering a box-adjacent cell while carrying `HEAVY` or `BALL` is also logged as an expensive error.
- **Opaque actions:** Family G actions (`TL, TR, FWD, BWD, PICK, DROP, TOG, NOOP`) + `DONE` (`terminal_flag = 1`),
  all freshly permuted.
- **Budget & frozen grounding:** `max_steps = 160`. Frozen grounding budget `K_B2 = 4` episodes (`target_n in (1, 2, 1, 2)`
  across the 4 slot rotations).
- **Strata & probes:**
  - Grounding: `target_n in (1, 2)` across 4 rotations.
  - Transfer: `target_n = 3` across 4 rotations.
  - Extrapolation: `target_n in (4, 5)` across 4 rotations.
  - Paired replenishment memory probes: 4 pairs ending with **identical** observable room state, visible items, `feat`,
    agent pose, and `target_n`, differing only in `hidden_box_count` (`target_n` vs. `target_n - 1`).
  - Matched hand-emptying probes: 3 controlled transitions verifying `+1` (valid box deposit) vs. `+0` (floor drop) vs.
    `+0` (rejected invalid delivery).

---

## 3. Stage 1 World-Validation Baselines & Gate Accounting

Before any K.6 agent is designed, three fully specified shortcut baselines are evaluated on gate seed `821`:
1. **`coord_displacement_b1`:** Attempts to infer displacement from observable coordinates in World B1; must score `0%`
   on paired memory probes and fail `G-K6-2`.
2. **`inventory_diff_b2`:** Attempts to infer deposit count from visible room item depletion in World B2; must score `0%`
   on paired replenishment probes and fail `G-K6-3`.
3. **`open_loop_fixed_horizon`:** Calibrates a fixed primitive step count per `target_n` and emits `done` open-loop across
   World A, World B1, and World B2; must fail paired memory probes, cancellation probes, and held-out extrapolation.

All evaluations report `solve_rate`, `timeout_rate`, `under_rate`, `over_rate`, and `paired_probe_accuracy` separately
by stratum (`grounding`, `transfer`, `extrapolation`). Timeouts and omitted `done` actions always count as failures.

---

## 4. Prior Work

See [prior-work.md](prior-work.md) (*Phase K.6 pre-design, 2026-12-09*) for full citations, search queries, and evidence tags:
- Finite-precision neural counters (`Weiss et al. 2018`; `Suzgun et al. 2019`) [abstract];
- Exact arithmetic extrapolation (`Madsen & Johansen 2020`, `NAU`/`NMU`) [abstract];
- Latent Reward Machines for POMDPs (`Toro Icarte et al. 2019`, `2022`) [abstract];
- Portable high-level planning representations (`James, Rosman & Konidaris 2020`) [abstract];
- Developmental abstraction principle (`Gelman & Gallistel 1978`) [familiar].

---

## 5. Computation Complexity & Measurement

- **World step complexity:** $O(N_{\text{ent}} \cdot D)$ per observation (`D = 32`, `N_ent <= 40`, `< 0.2 ms`/step on single CPU thread); storage $O(N_{\text{ent}} \cdot D)$ floats (`< 10 KB` per world instance).
- **Measured costs:** Every unit test, world check, and baseline run is wrapped by `experiments/k6_cost_ledger.py`
  and logged to `runs/phase_k6/cost-ledger.jsonl` (single-threaded CPU, `OPENBLAS_NUM_THREADS=1`).
