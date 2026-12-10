# Phase K.8 Milestone 2 — World R2 (`v2`) Contract Amendment (Path A + Option 1.3A)

**Date:** 2026-12-10 (Frozen 2026-12-10 following human sign-off)
**Status:** **Frozen**
**Amends:** [phase-k8-r2-world-gate-contract.md](phase-k8-r2-world-gate-contract.md) (`v1`, closed as failed `16/19` on `843` in [phase-k8-r2-v1-closure-report.md](phase-k8-r2-v1-closure-report.md)).
**Preserved:** All `v1` thresholds (reported separately), `v1` receipts (`r2-gate-843.json`, `r2-diag-843.json`), and seed reservations (`848–853` remain reserved).

---

## 1. Frozen Perimeter & Counter Fixes (Zero Visual Tuning)

### 1.1 Reset-Observation `away_code` (Closes Leak 1)
- `execute_r2_clauses_v2` reads `away_code = int(obs_0.disc[1, 2])` directly from the reset observation at `t = 0` (`at_recip = 0` by World R2 definition). Zero references to `world.run.schema.at_recip_codes`.

### 1.2 Live Full-Trace K.6 `advance` on Every Observed Transition
- During every `put` clause, `execute_r2_clauses_v2` calls `advance(k6_params, k6_val, EVENTS[pred_event])` on **every** observed transition (`EVT_INC` and `EVT_NULL`), and verifies its live integer readout `int(np.rint(k6_params[4] * k6_val))` against an independent full-trace K.6 `rollout` over the recorded predicted events (`0` discrepancies required).

### 1.3 Option 1.3A — Opaque Calibration of the 5 Non-`DONE`, Non-Pick Actuators
- **Explicit prior:** The agent knows the inventory of `5` non-`DONE`, non-pick actuator functions (`{MOVE_RECIP, MOVE_FLOOR, DROP, TOUCH_RECIP, COMMIT}`) and learns their opaque IDs without receiving canonical ordering from `run.schema.base_act_ids`. (`DONE` is marked by `obs_acts[:, 2] == 1`; entity pickups are marked by `obs_acts[:, 1] == entity_id`.)
- **Witness calibration budget (`<= 25` single-step probe transitions, logged separately):**
  1. `MOVE_RECIP`: unique `a ∈ A_5` changing `obs_disc[1, 2]` from reset `away_code` to `at_recip_code` while empty-handed (`carried_load = NaN`).
  2. `MOVE_FLOOR`: unique `a ∈ A_5 \ {MOVE_RECIP}` returning `obs_disc[1, 2]` from `at_recip_code` to `away_code`.
  3. `TOUCH_RECIP`: unique `a ∈ A_5 \ {MOVE_RECIP, MOVE_FLOOR}` toggling `obs_disc[2, 2]` at `at_recip_code` while empty-handed (`carried_load = NaN`).
  4. `DROP`: unique `a ∈ A_5 \ {MOVE_RECIP, MOVE_FLOOR, TOUCH_RECIP}` transitioning `carried_load: finite -> NaN` while carrying a pickable object at `away_code`.
- **`COMMIT` binding & paired 2-execution confirmation (accounted separately from the `<= 25`-transition witness budget):**
  - By elimination, the sole remaining actuator `a_rem ∈ A_5` is bound to `COMMIT`.
  - Confirmed on **one paired 2-clause fixture with two executions**:
    - Execution 1 (including `a_rem` after clause 1 pickup): terminal bit `solved == 1`;
    - Execution 2 (omitting `a_rem` on the exact same fixture): terminal bit `solved == 0`.
  - Both executions and their step counts are recorded separately in `actuator_calibration` in the scientific receipt.

### 1.4 Fixed `v1` Visual Decision Rule
- The `v1` visual decision rule (`room_mid` largest-gap split on `Model.visual(obs_0.feat[2:], enabled=True)`) is held **strictly fixed** with zero visual tuning, so any difference in task solves or expensive errors remains directly interpretable against `v1`.

---

## 2. Path A Prospective Holdout & Fidelity Criteria

### 2.1 Frozen Prospective Holdout Block (`substream = 300`, `64` Unseen Fixtures)
Generated deterministically per seed from `r2_rng(seed, 300)` (strictly disjoint from `v1`'s `substream = 2` fixtures):
- `16` `r2_object_grounding` episodes
- `16` `r2_deposit_counting` episodes
- `8` `r2_negation_pairs` episodes (`4` pairs, pair-shared permutation)
- `8` `r2_spatial_room_pairs` episodes (`4` pairs)
- `8` `r2_spatial_language_pairs` episodes (`4` pairs, fixed room, `light_ball` vs. `heavy_key`, pair-shared permutation)
- `8` `r2_chained_commands` episodes (`k = 2, 3`)

### 2.2 Path A `G-K8-2-v2` Verdict (Reported Separately From Original `v1` Threshold Verdicts)
Both the original `136`-fixture regression block and the fresh `64`-fixture prospective holdout block are evaluated with **both the gold decoder and the learned `K8R2Core` decoder routed through the exact same observation-limited, calibrated executor**:

- **Required `G-K8-2-v2` pass criteria:**
  1. **Startup, artifact, & zero-drift:** Static audit = `0` violations; K.5 SHA-256 exact (`max |Δθ_k5| = 0.0`); R1 `K801` checkpoint verified (`max |Δθ_cnt| = 0.0`); `E1–E4` selects `H4` (`hyp_refuted == [1, 1, 1, 0]`).
  2. **Opaque actuator calibration:** All 5 actuators bound within `<= 25` witness transitions + `2` paired `COMMIT` confirmation executions (`solved = [1, 0]`), matching ground-truth actuator roles `5/5`.
  3. **Live vs. replay K.6 verification:** `0` discrepancies between live full-trace `advance` counts and independent full-trace K.6 `rollout` across all counting episodes (`24` regression + `16` prospective).
  4. **Path A core–gold fidelity (primary claim):**
     - Original `136`-fixture regression block: **`0/136` decoded-clause mismatches AND `0/136` emitted-action-trace mismatches**;
     - Prospective `64`-fixture holdout block: **`0/64` decoded-clause mismatches AND `0/64` emitted-action-trace mismatches**;
     - Absolute task solves and expensive errors reported alongside agreement for both blocks (so shared K.5 visual failures are explicitly visible as task failures, never hidden).
  5. **Retained `v1` integrity, control, bridge, and masking checks:**
     - `r2_deposit_counting` (regression + prospective): `>= 0.98` 2-class `{EVT_INC, EVT_NULL}` event macro-F1 and `100%` exact final count vs. scorer `physical_deposits`;
     - `K801` round-trip (`< 32 KiB`) and `0` per-fixture action-trace mismatches under `reload`, `bijective_renaming`, and `obs_acts` row permutation across all `200` (`136 + 64`) fixtures;
     - Stage 1 negative controls: `landmark_blind` = `0/12` (regression) & `0/4` (prospective); `polarity_blind` = `0/12` (regression) & `0/4` (prospective);
     - Real `ReadingSense v1` English bridge: `covered >= 18/24`, `exec|cov >= 0.90`, `e2e >= 18/24`, `0/24` renaming mismatches;
     - Controlled nonce acquisition: `>= 10/12` (`24` teaching fixtures, total attempts reported);
     - Matched K.5-masked ablation (`enabled=False`): strictly more wrong-shape probes than K.5-active (`enabled=True`), with both task success and probe counts reported.
- **Separate `v1` threshold report:** Original `v1` absolute-solve thresholds (`136/136` oracle, `>= 23/24` grounding, `>= 15/16` chained) are reported separately in `v1_threshold_verdicts` and do not override `G-K8-2-v2`.

---

## 3. Execution & Closure Sequence
1. Implement `experiments/phase_k8_r2_v2_eval.py` and `tests/test_phase_k8_r2_v2.py` and run on gate seed `843` under `experiments/k8_cost_ledger.py` (two-fix stop rule).
2. If `G-K8-2-v2` passes on `843`, run development seeds `844`, `845`, `846`, `847` once each under `experiments/k8_cost_ledger.py` (reconstructing each dev seed's `feedback_ordered` R1 `K801` checkpoint deterministically and recording its SHA-256).
3. Write `docs/phase-k8-r2-v2-results.md` and `docs/phase-k8-closure.md` closing Phase K.8 with observed perception limits. Keep `848–853` reserved.
