# Phase K.8 Milestone 2 — World R2 (`v1`) Gate Seed `843` Closure Report

**Date:** 2026-12-10
**Contract Evaluated:** [phase-k8-r2-world-gate-contract.md](phase-k8-r2-world-gate-contract.md) (Frozen `v1`)
**Gate Outcome:** **FAILED (`16/19` gates passed; `3/19` failed on gate seed `843`)**
**Seed Hygiene:** Run closed on `843`. Development seeds `844–847` remain **untouched** for R2; smoke seed `848` and confirmation seeds `849–853` remain **reserved**.
**Preserved Receipts (unmodified):**
- Gate scientific receipt: [r2-gate-843.json](../runs/phase_k8/r2-gate-843.json)
- Gate runtime receipt: [r2-gate-843-runtime.json](../runs/phase_k8/r2-gate-843-runtime.json)
- Read-only causal diagnostic receipt: [r2-diag-843.json](../runs/phase_k8/r2-diag-843.json)
- K.5 artifact & capability probe receipt: [r2-k5-probe-843.json](../runs/phase_k8/r2-k5-probe-843.json)
- Process ledger: [cost-ledger.jsonl](../runs/phase_k8/cost-ledger.jsonl) (`r2-readiness-gate-843-pass3`, `r2-diag-843`)

---

## 1. Summary of Gate Results (`843`, `16/19` Passed, `3/19` Failed)

| Gate | Requirement (`v1`) | Observed (`843`) | Status |
|---|---|---|---|
| `G-K8-2-PRE` (6 startup/artifact gates) | `0` audit viol., K.5/R1 SHA-256 exact, `0.0` K.5/K.6 drift, `E1–E4` selects `H4` | All 6 satisfied (`5,008 B` `K801`, `max \|Δθ_k5\| = 0.0`, `max \|Δθ_cnt\| = 0.0`) | **PASS** |
| `G-K8-2-S0_oracle_all` | `136/136` (`100%`) across 6 strata, `0` expensive errors | **`128/136` (`94.1%`)**, `5` expensive errors | **FAIL** |
| `G-K8-2-S1` (`landmark_blind`, `polarity_blind`) | `0/12` spatial language, `0/12` negation | `0/12` spatial language, `0/12` negation | **PASS** |
| `G-K8-2_k801_roundtrip_and_traces` | Exact `K801` round-trip (`< 32 KiB`), `0/136` trace mismatches (`reload`/`rename`/`act_perm`) | `5,008 B`, `0/136` / `0/136` / `0/136` | **PASS** |
| `G-K8-2_object_grounding_23_24` | `>= 23/24` | **`22/24`** | **FAIL** |
| `G-K8-2_deposit_counting_23_24` | `>= 23/24` solved, `>= 23/24` exact count, `>= 0.98` 2-class macro-F1 | `23/24` solved, `24/24` exact count, `24/24` exact event-seq, `1.000` macro-F1 | **PASS** |
| `G-K8-2_negation_11_12` | `>= 11/12` both-correct | `12/12` | **PASS** |
| `G-K8-2_spatial_room_11_12` | `>= 11/12` both-correct | `11/12` | **PASS** |
| `G-K8-2_spatial_lang_11_12` | `>= 11/12` both-correct | `12/12` | **PASS** |
| `G-K8-2_chained_15_16` | `>= 15/16` | **`12/16`** | **FAIL** |
| `G-K8-2_english_bridge` | `cov >= 18/24`, `exec\|cov >= 0.90`, `e2e >= 18/24`, `0` rename mismatches | `23/24` cov, `22/23` (`95.7%`) exec\|cov, `22/24` e2e, `0/24` rename mismatches | **PASS** |
| `G-K8-2_nonce_10_12` | `>= 10/12` | **`11/12`** (`24` teaching fixtures, **`42` teaching attempts**, mean `3.5`/trial) | **PASS** |
| `G-K8-2_k5_masked_more_wrong_shape_probes` | Active wrong-shape probes `<` masked | `1` active (`22/24 + 23/24` solved) vs. `36` masked (`14/24 + 12/24` solved) | **PASS** |

---

## 2. Causal Diagnostic Findings (`r2-diag-843.json`)

1. **Core vs. Oracle Agreement (`136` Controlled Fixtures):**
   - `decoded_clause_mismatches = 0 / 136` and `emitted_action_trace_mismatches = 0 / 136`.
   - **Scope of claim:** Because both Stage 0 and Stage 2 called the shared `execute_r2_clauses` with the disclosed actuator mapping (§3), this `0/136` divergence is evidence about the **language decoder (`K8R2Core`) and shared executor consistency**—it does **not** certify zero-privilege execution.
2. **Observed Executor Success & Visual Counterexample (`ep = 53`):**
   - The observed success rate of this executor on `843` is **`128/136` (`94.1%`)**, with `8` missed/error fixtures (`2` grounding, `1` counting, `1` spatial room, `4` chained commands; all `<= 9/64` steps — zero timeouts, zero infeasible fixtures, zero scorer errors).
   - **Diagnostic-only privileged shape-corrected replay** (substituting scorer-known shape membership at the visual filter while keeping actions, K.5 `Model.interval()` weights, budgets, and scoring unchanged) cleared **`8/8` misses (`0/8` persisted)**.
   - **Concrete counterexample (`r2_object_grounding ep=53`):** `light_key` scored **`0.7084`** on frozen K.5 `Model.visual` while `light_ball` scored **`0.7561`** (`heavy_key = 0.8779`, `fixed_key = 1.0000`). This inversion rules out any monotone key-above-ball 1-D threshold on `Model.visual` for that room. It does **not** establish `94.1%` as a universal upper bound for every policy using frozen K.5; the privileged replay is recorded strictly as a diagnostic reference.
3. **Retrospective Full-Trace K.6 Rollout Check (`24` Counting Episodes):**
   - Rolling out the frozen K.6 counter over **every** predicted step event (including all `EVT_NULL` steps) agreed **`24/24` (`0` discrepancies)** with the executor's deposit-only integer count.
4. **Nonce Acquisition Cost (`11/12`):**
   - Across the `12` controlled nonce trials (`24` teaching fixtures total, `2` per trial), the learner used **`42` total teaching attempts** (`mean 3.5` attempts/trial, `1.75` attempts/teaching fixture; exact per-trial `solved_bits` in [r2-diag-843.json](../runs/phase_k8/r2-diag-843.json)).

---

## 3. Disclosed Perimeter Leaks in `v1` Executor

Two perimeter leaks in `execute_r2_clauses` ([phase_k8_r2_eval.py](../experiments/phase_k8_r2_eval.py)) were identified by the diagnostic audit and preclude certifying zero-privilege execution under `v1`:
1. **`at_recip_codes[0]` leak:** `ensure_floor()` read `world.run.schema.at_recip_codes[0]` directly from simulator internals instead of reading reset `obs_0.disc[1, 2]` (guaranteed away-code at `t = 0`).
2. **Semantically ordered `base_act_ids` leak:** `execute_r2_clauses` received `run.schema.base_act_ids = (MOVE_RECIP, MOVE_FLOOR, DROP, TOUCH_RECIP, COMMIT, DONE)` in canonical order, whereas the frozen perimeter marks only `DONE` (`obs_acts[:, 2] == 1`) and entity pickups (`obs_acts[:, 1] == entity_id`).

Both leaks and the next scientific framing are addressed in the separately versioned amendment draft [phase-k8-r2-v2-contract-amendment.md](phase-k8-r2-v2-contract-amendment.md).
