# Phase K.8 Milestone 1 — Stage 2 `G-K8-1` Gate & Curriculum Ablation Results (Gate Seed `843`)

**Date:** 2026-12-10
**Contract:** [phase-k8-r1-world-gate-contract.md](phase-k8-r1-world-gate-contract.md) (Frozen)
**Agent Design:** [phase-k8-agent-design.md](phase-k8-agent-design.md)
**Receipts:**
- Deterministic scientific receipt: [r1-gate-843.json](../runs/phase_k8/r1-gate-843.json)
- Runtime receipt: [r1-gate-843-runtime.json](../runs/phase_k8/r1-gate-843-runtime.json)
- Process ledger: [cost-ledger.jsonl](../runs/phase_k8/cost-ledger.jsonl) (`r1-core-unit-tests-pass2`, `r1-stage2-gate-843`)

---

## 1. Structural & Unit-Test Verification (`843`)

- **Unit tests (`tests/test_phase_k8_core.py` + `tests/test_phase_k8_r1_world.py`):** **`17/17` passed** (`0.165 s` test time; `2.245 s` ledger wall time), including:
  - Static language-independence audit on `src/phase_k8_core/`: **`0` violations** (`PASSED`).
  - `K801` binary checkpoint: **`7,392 B` (`7.22 KiB`, `< 32 KiB` cap)**, exact byte round-trip (`blob1 == blob2`), and **`0/145` per-fixture `(chosen_alt, emitted_action_ids)` mismatches** through termination after reload.
  - Frozen K.6 counter (`seed = 821`, `21/21` probes, `40 B`): **`max |Δθ_cnt| = 0.0`** across all three curricula and reload.
  - Bijective lemma-ID renaming invariance: **`0/145` per-fixture `(chosen_alt, emitted_action_ids)` mismatches** through termination.
  - `obs_acts` row-permutation invariance: **`0/145` per-fixture `(chosen_alt, emitted_action_ids)` mismatches** through termination.
  - Explicit unbound-`k=2` gate-seed unit test: verified that starting with two completely unbound leaves on a `t1_k2` episode emits a concrete `2 × 2` proposal on `attempt 0` and advances to 4 distinct concrete proposals after failed terminal bits (`solved == 0`).

---

## 2. `G-K8-1` Behavioral Gate Results on `feedback_ordered` (Seed `843`)

All **`15/15`** `G-K8-1` structural and behavioral gates **PASSED** (`all_passed: true`, `4.041 s` ledger wall time):

| Stratum | `K8LanguageCore` (`feedback_ordered`, `K801`) | Authoritative Gate Threshold | Status |
|---|---:|---:|---|
| `r1_grounding` | **`24/24`** | `>= 23/24` | **PASS** |
| `r1_numeral_transfer` | **`9/9`** | `>= 8/9` | **PASS** |
| `r1_length_and_shape_extrap` (overall) | **`48/48`** | `>= 44/48` | **PASS** |
| — `k = 3` (`d = 2`) | **`16/16`** | `>= 14/16` | **PASS** |
| — `k = 4` balanced (`d = 2`) | **`12/12`** | `>= 11/12` | **PASS** |
| — `k = 4` left-skewed (`d = 3`) | **`10/10`** | `>= 9/10` | **PASS** |
| — `k = 4` right-skewed (`d = 3`) | **`10/10`** | `>= 9/10` | **PASS** |
| `r1_nested_precedence_pairs` | **`16/16`** (`32/32` eps) | `>= 15/16` | **PASS** |
| `r1_parse_ambiguity` (both-worlds / first-choice / bumps) | **`16/16`** / **`32/32`** / **`0`** | `>= 15/16` & `>= 30/32` | **PASS** |

The audited `7.22 KiB` `K801` numeric core reproduces the Stage 1 `two_entry_table_tree` benchmark (`100%` across all 5 strata) while adding strict language independence, raw binary persistence, and unified joint `k = 1 / k = 2` proposal search.

---

## 3. Isolated Feedback-Curriculum Ablation (`843`, Final & Frozen Matched-Cost Checkpoints)

All three curricula ran on the **exact same 48-episode `T1` multiset, room layouts, initial parameters, retry ceiling (`R_max = 12`), and unified proposal/update rules**, with frozen evaluation (`0` updates, `0` retries) at every checkpoint:

### 3.1 Final Held-Out Performance & Total Cumulative Training Cost

| Curriculum | `T1` Solved | Total Attempts | Total Retries | Total Env Steps | `n_updates` | Final Held-Out (`grd / num3 / ext / nst / amb`) |
|---|---:|---:|---:|---:|---:|---|
| **`feedback_ordered`** (`k=1 -> k=2`) | **`48/48`** | **`64`** | **`16`** | **`207`** | `64` | **`24/24` \| `9/9` \| `48/48` \| `16/16` \| `16/16`** |
| **`feedback_shuffled`** (mixed) | `45/48` | `87` | `39` | `315` | `87` | **`24/24` \| `9/9` \| `48/48` \| `16/16` \| `16/16`** |
| **`feedback_reversed`** (`k=2 -> k=1`) | `47/48` | `79` | `31` | `298` | `79` | **`24/24` \| `9/9` \| `48/48` \| `16/16` \| `16/16`** |

### 3.2 Matched Attempt-Budget Checkpoints (`C ∈ {16, 32, 48, 64, 96}`)

| Checkpoint `C` | `feedback_ordered` (`steps` \| `grd / num3 / ext / nst / amb`) | `feedback_shuffled` (`steps` \| `grd / num3 / ext / nst / amb`) | `feedback_reversed` (`steps` \| `grd / num3 / ext / nst / amb`) |
|---:|---|---|---|
| **`16` att** | `42` st \| `5/24, 0/9, 0/48, 0/16, 0/16` | `48` st \| `3/24, 0/9, 0/48, 0/16, 0/16` | `76` st \| `0/24, 0/9, 0/48, 0/16, 0/16` |
| **`32` att** | `81` st \| `11/24, 0/9, 0/48, 0/16, 0/16` | `122` st \| `3/24, 0/9, 0/48, 0/16, 0/16` | `140` st \| `12/24, 0/9, 0/48, 0/16, 0/16` |
| **`48` att** | `143` st \| `18/24, 9/9, 0/48, 0/16, 0/16` | `183` st \| `15/24, 6/9, 20/48, 5/16, 0/16` | `206` st \| `23/24, 0/9, 48/48, 16/16, 16/16` |
| **`64` att** | **`207` st \| `24/24, 9/9, 48/48, 16/16, 16/16`** *(done)* | `238` st \| `24/24, 9/9, 48/48, 16/16, 16/16` | `253` st \| `23/24, 0/9, 48/48, 16/16, 16/16` |
| **`96` att** | **`207` st \| `24/24, 9/9, 48/48, 16/16, 16/16`** *(done)* | `315` st \| `24/24, 9/9, 48/48, 16/16, 16/16` *(done at 87)* | `298` st \| `24/24, 9/9, 48/48, 16/16, 16/16` *(done at 79)* |

### 3.3 Scientific Interpretation (Gate Seed `843`)
1. **No curriculum blocks final convergence:** Once unbound `k = 2` joint proposal search is implemented uniformly, all three curricula converge to `100%` on all 5 strata by the end of `T1`.
2. **Lower total interaction cost under `feedback_ordered`:** `feedback_ordered` finishes all `48` training episodes in `64` attempts / `207` environment steps (`1.23×` fewer attempts and `1.44×` fewer steps than `feedback_reversed`; `1.36×` fewer attempts and `1.52×` fewer steps than `feedback_shuffled`).
3. **Matched-attempt vs. nearby-step comparison:** `C = 48` is matched on cumulative attempts (`feedback_reversed` at `206` steps has already seen connectives and solves `48/48` extrap / `16/16` nested / `16/16` ambig while remaining `0/9` on numeral transfer; `feedback_ordered` at `143` steps has `9/9` numeral transfer and `0/48` extrap). Comparing two nearby observed checkpoints (`feedback_ordered` at `C = 64`, `207` steps vs. `feedback_reversed` at `C = 48`, `206` steps), `feedback_ordered` has reached `100%` across all five strata while `feedback_reversed` is still `0/9` on numeral transfer.

---

## 4. Next Step

`G-K8-1` passed cleanly on gate seed `843`. Per the frozen execution order, the next step is **R1 development validation on seeds `844–847`** (one run each via `experiments/k8_cost_ledger.py`), followed by the **Milestone 2 (R2) Readiness Gate on seed `843`**.
