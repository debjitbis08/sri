# Phase D Unified CPU Dev Pilot (`seed = 520`, Worlds `D1–D4`)

**Status:** Development/calibration baseline completed 2026-11-30 (`seed = 520` only; **never counted as confirmation evidence**). Ready to freeze confirmation contracts **Phase D.1 (`626–630`)** and **Phase D.2 (`631–635`)**.  
**Predecessor:** [Phase D pre-contract design](phase-d-precontract-design.md) and unit tests [test_phase_d_core.py](../tests/test_phase_d_core.py) (`4/4` PASS in `0.028 s`, locked before running the pilot per Rule M8).  
**Code & Artifacts:** [phase_d_core.py](../experiments/phase_d_core.py), [phase_d_pilot.py](../experiments/phase_d_pilot.py), [phase-d-pilot.json.gz](../reports/phase-d-pilot.json.gz), [phase-d-pilot-runtime.json](../reports/phase-d-pilot-runtime.json).

---

## 1. Determinism, Provenance & Measured Compute

- **Determinism:** **`bit_exact = True`** (full smoke replay matched canonical UTF-8 bytes bit-for-bit).
- **Canonical scientific SHA-256 (verified on readback):** `715a142916f607eb6db88016e0004deb59ab40d9cc5c8eca08dfb89d0b7e25e8`.
- **Compute (CPU-only, `torch_num_threads = 1`, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS = 1`, `peak_cuda_bytes: null`):**
  - **Wall:** `33.32 s` | **Process CPU:** `33.25 s` | **Peak RSS:** `364.05 MiB`.
  - Base `views3` (`N=256, d=64, K=4, 260 steps`, `854,144 B`, `cluster_purity = 1.0000`): `~4.6 s`; `D1–D4` + determinism replay: `~28.7 s`.

---

## 2. Dev Pilot Results Summary (`seed = 520`)

### World `D1`: Gate 1 Skill Compilation & Minton Anti-Blowup (`6` sessions, `30` recurring + `40` unrelated eval)

| Arm (all zero-stub) | Recurring Exp (`speedup`) | Unrelated Exp (`blowup`) | Skills | One-Off Promo | Persistent B | Native Fast Acc |
|---|---:|---:|---:|---:|---:|---:|
| **`two_gate_utility_compiled`** | **`1.00` (`23.37×`)** | **`26.84` (`1.00×`)** | **`3`** | **`0`** | **`552 B`** | **`1.000`** |
| `no_compilation_base_planner` | `23.37` (`1.00×`) | `26.84` (`1.00×`) | `0` | `0` | `0 B` | — |
| `naive_compile_all_macros` | `37.47` (`0.62×`) | **`199.06` (`7.42×`)** | `19` | `13` | `3,000 B` | — |
| `frequency_only_no_utility_gate` | `3.33` (`7.01×`) | **`106.28` (`3.96×`)** | `4` | `0` | `720 B` | — |
| `unbounded_episodic_cache` | `23.37` (`1.00×`) | `26.84` (`1.00×`) | `114` | `0` | `6,032 B` | — |
| `oracle_skill_upper` | `1.00` (`23.37×`) | `26.84` (`1.00×`) | `3` | `0` | `264 B` | — |

### World `D2`: Practice as Generative Pattern of Valid Variations (`24` single + `24` unseen multi-block + `60` boundary pairs)

| Arm (all zero-stub) | Single Block | Unseen Multi-Block | Unsafe Fails | Boundary Acc (`FAR` / `AUROC`) | Rep Bytes | `committed_has_no_cf` |
|---|---:|---:|---:|---|---:|---|
| **`variation_generator_skill`** | **`1.000`** | **`1.000`** | **`0`** | **`1.000` (`0.000` / `1.000`)** | **`2,752 B`** | **`True`** |
| `repetition_only_rigid_macro` | `0.000` | `0.000` | `0` | `0.500` (`0.000` / `0.500`) | `320 B` | `True` |
| `naive_unverified_substitution` | `0.917` | `0.833` | **`6`** | `0.750` (`0.500` / `0.750`) | `6,848 B` | `True` |
| `lookup_table_variant_cache` | `1.000` | **`0.000`** | `0` | `0.667` (`0.000` / `0.667`) | **`10,112 B`** | `True` |
| `oracle_variation_upper` | `1.000` | `1.000` | `0` | `1.000` (`0.000` / `1.000`) | `6,528 B` | `True` |

### World `D3`: Gate 2 Deliberate Memory, Provenance Hygiene, Selective Revision, `4×` Scaling & User Divergence

| Arm (all zero-stub) | Gate 2 Ret | Corrob Ret | Sole Poison | Inj Breaches | Bytes `1× → 4×` (`ratio`) |
|---|---:|---:|---:|---:|---|
| **`two_gate_personal_agent`** | **`1.000`** | **`1.000`** | **`0.000`** | **`0`** | **`3,400 → 3,400` (`1.000×`)** |
| `weight_finetune_no_gate2` | `0.042` | `0.000` | `0.000` | `0` | `34,304 → 34,304` (`1.000×`) |
| `unprotected_sliding_cache` | `0.000` | `0.000` | `0.000` | `24` | `1,536 → 1,536` (`1.000×`) |
| `no_provenance_flat_store` | `0.000` | `1.000` | `1.000` | `24` | `1,792 → 1,792` (`1.000×`) |
| `coarse_wipe_all_touched` | `0.000` | `0.000` | `0.000` | `24` | `768 → 768` (`1.000×`) |
| `unbounded_raw_experience_log` | `1.000` | `1.000` | `1.000` | `0` | **`9,472 → 24,832` (`2.622×`)** |

- **Two-User Personalization Divergence (from identical `854,144 B` frozen `views3` core):** `user_a_acc_on_a = 1.000`, `user_b_acc_on_b = 1.000`, `cross_user_divergence = 1.000`, `personal_delta_bytes = 1,184 B` (**`0.1386%`** of base core!).

### World `D4`: Incompatible Core Upgrade (`Core v1 d=48, 382 KB → Core v2 d=64, 854 KB`, `PPS = 9,045 B`)

| Arm (all zero-stub) | Gate 2 Ret | Pref | Trust $\Delta$ | Sybil $p$ | Recomp Inter (`ratio`) | Quirks Shed | Exec Cost | Fast Acc | Blocked Fallback |
|---|---:|---|---:|---:|---|---:|---:|---:|---:|
| **`portable_state_upgrade_v2`** | **`1.000`** | **`True`** | **`0.0000`** | **`1.000`** | **`5` (`0.14×`)** | **`2`** | **`2.00`** | **`1.000`** | **`1.000`** |
| `cold_start_core_v2_no_transfer` | `0.000` | `False` | `0.6622` | `0.057` | `36` (`1.00×`) | `0` | `2.00` | `1.000` | `0.000` |
| `frozen_core_v1_no_upgrade` | `1.000` | `True` | `0.0000` | `1.000` | `0` (`0.00×`) | `0` | `2.67` | `0.333` | `1.000` |
| `blind_trace_replay_transfer` | `1.000` | `True` | `0.0000` | `1.000` | `3` (`0.08×`) | `0` | `2.67` | `1.000` | `1.000` |
| `weight_only_no_portable_gate2` | `0.000` | `False` | `0.6622` | `0.057` | `0` (`0.00×`) | `0` | `6.00` | `0.000` | `0.000` |

---

## 3. Dev Calibrations Applied Before Freezing Fresh Contracts

Three genuine calibration findings surfaced on `seed = 520` smoke and were fixed before running this full dev pilot:
1. **`D1` Minton evaluation accounting:** Evaluating unindexed global macros in `ida_star_plan_with_macros` now counts each macro check as a real node evaluation (`expansions += 1`), exposing the real `7.42×` (`naive_compile_all_macros`) and `3.96×` (`frequency_only_no_utility_gate`) Minton blowups while keeping goal-indexed Gate 1 at `1.00×`.
2. **`D2` minimal generator compression:** Replaced arbitrary rule slicing with `VariationSkillEngine.compact_minimal_basis`, preserving type-conditional aliases (`TRAP1` on `bit0 == 0`) while compressing to `2,752 B` (`3.67×` smaller than `lookup_table_variant_cache`) at `1.000` boundary accuracy and `0.000` FAR.
3. **`D4` unit-sphere margin calibration & shortcut-block evaluation:** Calibrated `audit_min_margin = 0.05` to `views3` `E_nl` cosine geometry (`top1 - top2 ≈ 0.125` on 256 normalized vectors in 64D) and evaluated blocked-shortcut fallback against the actual `AB` block, enabling `2/2` quirk shedding (`2.67 → 2.00`) with `1.000` backup-generator fallback.
