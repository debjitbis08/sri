# Phase K.8 Milestone 1 — World R1 Stage 0 & Stage 1 Baseline Report (Gate Seed `843`)

**Date:** 2026-12-10
**Contract:** [phase-k8-r1-world-gate-contract.md](phase-k8-r1-world-gate-contract.md) (Frozen)
**Receipts:**
- Deterministic scientific receipt: [r1-baseline-843.json](../runs/phase_k8/r1-baseline-843.json)
- Runtime receipt: [r1-baseline-843-runtime.json](../runs/phase_k8/r1-baseline-843-runtime.json)
- Serialized shared-slate `T1` transcript: [r1-t1-transcript-843.npz](../runs/phase_k8/r1-t1-transcript-843.npz) (`249,172 B`, `243.3 KiB`)
- Process ledger: [cost-ledger.jsonl](../runs/phase_k8/cost-ledger.jsonl) (`r1-unit-tests-pass2`, `r1-stage0-stage1-gate-843-pass2`)

---

## 1. Startup & Structural Verification (`843`)

- **Unit tests (`tests/test_phase_k8_r1_world.py`):** **`13/13` passed** (`0.051 s` test time; `2.142 s` ledger wall time), verifying:
  - `validate_numeric_parseslate` (positive + 6 negative cases: self-reference, duplicate child, cycle, unreachable populated frame, non-zero invalid slot, non-zero padded row),
  - Exact stratum counts and feasibility of all `169` fixtures (`24 t1_k1 + 24 t1_k2 + 24 grounding + 9 numeral_transfer + 48 extrap + 32 nested + 32 ambig`),
  - Strict exclusion of `(BWD/TL/TR, 3)` from all `T1` leaves (including `k = 2`),
  - Identifiability of all `24/24` `t1_k2` connective episodes,
  - Nested-pair invariant (`16/16` pair-shared `mentions`/`frames` bytes, disjoint `target_events`),
  - Ambiguity-pair invariant (`16/16` byte-identical candidate arrays across `W_0/W_1`, flipped feasible index, `16/32` exact balance, and 100% calibration coverage of all queried `(local_code, act_id)` entries),
  - Shuffled `obs_acts` rows and reset `obs_disc[0, 2] == no_exec_code`.
- **Frozen K.6 counter (`seed = 821`):** `21/21` direct probes, `40 B`, `params_sha256 = 9649a1f9c3a60a8f7bc2de7b3ac8de5dd6a8ddb49386945ec3a1174cb6a121dc`, **`max |Δθ_cnt| = 0.0`**.
- **Deterministic kinematic calibration:** `80` single-step transitions (`16` local wall patterns $\times$ `5` non-`DONE` actions), `80` `(local_code, act_id)` entries in `(P_exec, T_next)`.

---

## 2. Stage 0 Oracle & Stage 1 Baseline Results (Gate Seed `843`)

All **`14/14`** Stage 0 (`G-K8-1-S0`) and Stage 1 (`G-K8-1-S1`) gates **PASSED** (`all_passed: true`, `1.330 s` total runner time, `3.402 s` ledger wall time).

| System | `r1_grounding` (`/24`) | `r1_numeral_transfer` (`/9`) | `r1_extrap` (`/48`) [k3 / bal / left / right] | `r1_nested_pairs` (`/16` pairs) | `r1_parse_ambiguity` (`/16` both, `/32` first, bumps) | Gate Status |
|---|---:|---:|---|---:|---|---|
| **Stage 0 Oracle** (`obs_acts` perm-invariant = `True`) | **24/24** | **9/9** | **48/48** (`16/16`, `12/12`, `10/10`, `10/10`) | **16/16** (`32/32` eps) | **16/16** (`32/32` first, `0` bumps) | **PASS (`G-K8-1-S0`)** |
| **`two_entry_table_tree`** *(T1 feedback-only learner)* | **24/24** | **9/9** | **48/48** (`16/16`, `12/12`, `10/10`, `10/10`) | **16/16** (`32/32` eps) | **16/16** (`32/32` first, `0` bumps) | **Reported (`G-K8-1-S1`)** |
| **`k7_fixed_frame`** *(fixed `k <= 2`)* | 24/24 | 9/9 | **0/48** (`0/16`, `0/12`, `0/10`, `0/10`) | **0/16** (`0/32` eps) | 0/16 (`16/32` first, `0` bumps) | **PASS (`0/48`, `0/16`)** |
| **`bag_of_leaf_frames`** *(strips `discourse_edges`)* | 18/24 | 9/9 | 5/48 (`4/16`, `0/12`, `1/10`, `0/10`) | **0/16** (`5/32` eps) | 0/16 (`16/32` first, `15` bumps) | **PASS (`0/16`)** |
| **`top1_parse_blind`** *(always commits `alt 0`)* | 24/24 | 9/9 | 48/48 (`16/16`, `12/12`, `10/10`, `10/10`) | 16/16 (`32/32` eps) | **0/16** (**16/32** first, `16` bumps) | **PASS (`0/16`, `16/32`)** |

### Stage 1 Competitive Baseline (`two_entry_table_tree`) Training Coverage (`T1`, Seed `843`)
- **Total `T1` cost:** `48/48` episodes solved in **`52` attempts** (`4` retries total across `48` episodes, `176` environment steps).
- **Bindings learned strictly from terminal `solved` feedback:**
  - Predicates (`4/4`): IDs `107 (5 hits)`, `110 (9 hits)`, `111 (5 hits)`, `116 (5 hits)`
  - Numerals (`3/3`): IDs `104 (4 hits)`, `105 (11 hits)`, `114 (9 hits)`
  - Connectives (`2/2`): IDs `103 (12 hits)`, `109 (12 hits)`
- **Scientific takeaway:** A minimal 2-entry connective-direction table + learned leaf bindings + generic recursive binary tree traversal + calibrated opaque `(P_exec, T_next)` prefix check already achieves `100%` across all five R1 strata (`24/24`, `9/9`, `48/48`, `16/16`, `16/16`) from `52` terminal-feedback attempts—establishing a sharp, transparent benchmark for Stage 2's strictly language-independent `src/phase_k8_core/` (`K801` raw numeric binary) and isolated curriculum-order ablation.
- **Disclosed Stage 1 trainer branch limitation (preserved receipt):** `train_stage1_two_entry_baseline` in [phase_k8_r1_baselines.py](../experiments/phase_k8_r1_baselines.py) only constructs a `k = 2` proposal once both leaf bindings are resolved (`proposal = []` otherwise). On ordered `T1` (`k = 1` before `k = 2`), all leaves are learned before the first `k = 2` episode so that branch is never entered. Stage 2's unified core (`src/phase_k8_core/`) implements full joint `(leaf_bindings, direction)` enumeration for unbound `k = 2` episodes (verified by an explicit gate-seed unit test) and uses the identical proposal/update rules across all three curricula (`feedback_ordered`, `feedback_shuffled`, `feedback_reversed`).

---

## 3. One-Pass Mechanical Bug Caught & Fixed by Stage 0

On the initial `843` run (`r1-stage0-stage1-gate-843`), Stage 0 Oracle scored `46/48` on `r1_length_and_shape_extrap` because `sample_feasible_open_pose` fell back to `(5, 5, 0)` when a sampled 4-leaf sequence walked `> 4` straight steps into a wall. Pass 2 (`r1-stage0-stage1-gate-843-pass2`) fixed fixture sampling to search all interior poses and added a feasibility unit test across all `169` fixtures; all `14/14` gates then passed cleanly.
