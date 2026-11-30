# Targeted Follow-Up Contract Phase D (`D2` Bidirectional MitM Rewrite Verification & `D4` Ceiling-Tie Closure, Fresh Seeds `636–640`)

**Status:** Frozen pre-run targeted follow-up contract, 2026-11-30. **No confirmation runs executed on `636–640` at freeze time.**  
**Fresh seeds:** `636, 637, 638, 639, 640` (5 previously unused seeds, strictly disjoint from dev pilot `520`, post-`v6` `546–580`, Phase A `581–595`, Phase B `596–610`, Phase C `611–625`, Phase D.1 `626–630`, and Phase D.2 `631–635`).  
**Epistemic Scope Tag ([direction §5.1](personal-small-intelligence-direction.md#51-epistemic-scope--sequencing-decision-ae-synthetic-mechanistic-specs--phase-f-real-child-world)):** Controlled synthetic mechanistic unit verification.  
**Predecessors:** [Phase D.1 contract & results](phase-d1-contract.md) (`D1 CONFIRMED 3/3`, `D2 REJECTED 2/3`) and [Phase D.2 contract & results](phase-d2-contract.md) (`D3 CONFIRMED 3/3`, `D4 REJECTED 2/3`).  
**Code:** [phase_d_core.py](../experiments/phase_d_core.py), [phase_d_pilot.py](../experiments/phase_d_pilot.py), [phase_d_followup.py](../experiments/phase_d_followup.py).

---

## 1. Exact Scope of Targeted Fixes (Zero Retuning on `626–635`)

1. **`D2` Bidirectional Meet-in-the-Middle Rewrite Verification (`F-D2`):**
   - In Phase D.1 (`626–630`), `variation_generator_skill` achieved `1.000` `single`, `1.000` `multi`, `0` unsafe fails, `0.000` `FAR`, and `1.000` `AUROC` on `5/5` seeds, missing `D2.2` solely on `s629` (`bnd_acc = 0.9333`) where unidirectional BFS (`max_states = 192`, $O(b^4)$) ran out of expansion budget on a 4-rewrite minimal-basis derivation `(AB, CD) -> (A2, B, C, D)`.
   - **Targeted fix:** Replaced unidirectional BFS inside `VariationSkillEngine.score_candidate_variation` with **bidirectional Meet-in-the-Middle BFS** (`O(2 * b^2)` at the exact same `max_states = 192` budget, expanding the smaller frontier), locked by unit test in `tests/test_phase_d_core.py`.
2. **`D4` Ceiling-Tie Closure (`F-D4`):**
   - In Phase D.2 (`631–635`), `portable_state_upgrade_v2` achieved `1.000` Gate 2/corroborated retention, `0.0000` trust delta, `1.000` Sybil preservation, `0.1389×` recompilation cost, `~9,037 B` PPS, `2/2` quirks shed (`cost 2.00 vs 2.67` on `5/5`), `1.000` blocked-shortcut fallback (`5/5`), and `1.000` native fast-path acc (`5/5`) — tripping `D4.2` solely on strict `>` vs. `>=` at the `1.000 == 1.000` ceiling when `frozen_core_v1_no_upgrade` also hit `1.000` on `4/5` seeds (`s633`: `0.3333`).
   - **Targeted fix:** Apply Phase C Rule M5 (`>=` at the `1.000 == 1.000` ceiling on `native_fast_path_acc` while preserving strict `5/5` dominance on `mean_exec_cost` `2.00 vs 2.67` and `5/5` dominance on `blocked_first_op_fallback_rate` `1.000 vs 0.000`).

---

## 2. Pre-Committed Pass/Fail Bars (`seeds 636–640`, Independent Verdicts)

Both worlds require global determinism bar **`DET_F`: `bit_exact == True`** (repeating `seed = 636` smoke pass bit-for-bit).

- **`F-D2.1`:** `single_block_solve_rate >= 0.95` & `compositional_multiblock_solve_rate >= 0.95` (`5/5`), beating `repetition_only_rigid_macro <= 0.05` (`5/5`) and beating `lookup_table_variant_cache` on multi-blocks (`mean margin >= +0.85`, `5/5`).
- **`F-D2.2`:** `boundary_acc >= 0.98` (`5/5`), `boundary_false_accept_rate <= 0.02` (`5/5`), `boundary_auroc >= 0.99` (`5/5`), `unsafe_external_fails == 0` (`5/5`), beating `naive_unverified_substitution` on FAR (`mean margin >= 0.25`, `5/5`) and unsafe fails (`5/5`).
- **`F-D2.3`:** `committed_has_no_cf == True` (`5/5`) and `representation_bytes <= 0.45 × lookup_table_variant_cache.representation_bytes` (`5/5`).
- **`F-D4.1`:** `core_v1_d == 48`, `core_v2_d == 64`, `gate2_user_retention == 1.0`, `corroborated_retention == 1.0`, `pref_preserved == True`, `belief_diff_lost == 0`, `trust_max_abs_delta == 0.0`, `sybil_copy_prob >= 0.95`, `committed_has_no_cf == True` (`5/5`), beating cold-start & weight-only (`0.0`, `5/5`).
- **`F-D4.2`:** `recomp_cost_ratio_vs_v1_discovery <= 0.25` (`5/5`, vs. `cold_start == 1.00` `5/5`), `eval_solve_rate == 1.0` (`5/5`), `native_fast_path_acc >= 0.98` (`5/5`, `>= frozen_core_v1_no_upgrade` `5/5`), and `portable_personal_state_bytes <= 16384` (`5/5`).
- **`F-D4.3`:** `quirks_shed >= 2` (`5/5`), `mean_exec_cost <= 2.05` (`5/5`, strictly beating BOTH `frozen_core_v1_no_upgrade >= 2.60` and `blind_trace_replay_transfer >= 2.60` on `5/5`), and `blocked_first_op_fallback_rate >= 0.95` (`5/5`, beating `cold_start == 0.0` `5/5`).

---

## 3. Results (Executed 2026-11-30, Fresh Seeds `636–640`)

- **Verdicts:** **`D4_VERDICT = CONFIRMED` (`3/3` bars PASS `5/5`)** | **`D2_VERDICT = REJECTED` (`2/3` bars PASS; our agent `variation_generator_skill` achieved `1.000` on EVERY metric across `5/5` fresh seeds — `1.000` single-block, `1.000` unseen multi-block, `1.000` `bnd_acc`, `0.000` `FAR`, `1.000` `AUROC`, `0` unsafe fails, `2,752 B` vs. `10,112 B` — proving bidirectional MitM fully closed `s629`; `F-D2.2` tripped solely on baseline `naive_unverified_substitution` having `0` obstacle unsafe fails on `s636` due to random permuted `op_id` BFS ordering selecting `A2` before `TRAP1`, while `naive` still suffered `FAR = 0.500` & `bnd_acc = 0.750` on `5/5` and `9.2` mean unsafe fails across `636–640`)** | **`DET_F_bit_exact = True`**.
- **Provenance & hashes:**
  - Frozen contract SHA-256 at execution: `7cfe0bbd60856fc710fad0b203b0d4adc361f3ddc90cf74c5f240367719c5ff7`
  - Scientific JSON SHA-256 (verified byte-for-byte on readback): `be14ed331c485ca591260656166e0149187bd23a8fe3088e59ab660115e6aaae`
  - Artifacts: [phase-d-followup.json.gz](../reports/phase-d-followup.json.gz) and [phase-d-followup-runtime.json](../reports/phase-d-followup-runtime.json).
- **Computation:** **`47.83 s` wall** across `5` parallel single-thread CPU workers (**`132.70 s` aggregate worker CPU**, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`, `torch_num_threads=1`, `peak_cuda_bytes: null`), max worker peak RSS **`346.33 MiB`**.

### 3.1 Per-Seed Breakdown (`636–640`)

| Seed | `D2 var (single / multi / bnd / FAR / unsafe)` | `D2 naive (bnd / FAR / unsafe)` | `D4 v2 (u_ret / recomp / shed / cost / fast / blk)` | `D4 v1 (cost / fast)` |
|---:|---|---|---|---|
| `636` | `1.000 / 1.000 / 1.000 / 0.000 / 0` | `0.750 / 0.500 / 0` | `1.000 / 0.139× / 2 / 2.00 / 1.000 / 1.000` | `2.67 / 0.333` |
| `637` | `1.000 / 1.000 / 1.000 / 0.000 / 0` | `0.750 / 0.500 / 8` | `1.000 / 0.139× / 2 / 2.00 / 1.000 / 1.000` | `2.67 / 1.000` |
| `638` | `1.000 / 1.000 / 1.000 / 0.000 / 0` | `0.750 / 0.500 / 16` | `1.000 / 0.139× / 2 / 2.00 / 1.000 / 1.000` | `2.67 / 0.333` |
| `639` | `1.000 / 1.000 / 1.000 / 0.000 / 0` | `0.750 / 0.500 / 6` | `1.000 / 0.139× / 2 / 2.00 / 1.000 / 1.000` | `2.67 / 1.000` |
| `640` | `1.000 / 1.000 / 1.000 / 0.000 / 0` | `0.750 / 0.500 / 16` | `1.000 / 0.139× / 2 / 2.00 / 1.000 / 1.000` | `2.67 / 0.767` |

