# Targeted Follow-Up Contract Phase F (`F-F3`): Emergent Operator-Response Typing Parsimony Fix (`seeds 666–670`)

**Status:** Frozen pre-run targeted follow-up contract, 2026-11-30. **No follow-up runs executed at freeze time.**  
**Fresh seeds:** `666, 667, 668, 669, 670` (5 strictly unused fresh seeds, disjoint from dev pilot `520`, Phases A–E `546–655`, Phase F.1 `656–660`, and Phase F.2 `661–665`).  
**Predecessor:** [Contract Phase F.2](phase-f2-contract.md) (`661–665`, where `F4 = CONFIRMED`, `F3.2 = PASS 5/5`, `F3.3 = PASS 5/5`, and `F3.1` tripped solely on `s665` `valid_query_accept_rate = 0.750` due to `OperatorResponseTypeClusterer`'s `cnt >= int(0.05 * total)` parsimony cutoff pruning confirmed-positive minority target clusters, contradicting [set-types-geometry-v1 Finding 2](set-types-geometry-v1-results.md)).  
**Targeted 2-line fix in [phase_f_core.py](../experiments/phase_f_core.py):** `rel_src_types[r]` and `rel_tgt_types[r]` now exclude unobserved off-type clusters (`cnt == 0`) via parsimony while retaining every cluster with confirmed positive observations (`cnt >= 1`). Zero changes to `F3` test harness, baselines, or bar thresholds.  
**Code:** [phase_f_core.py](../experiments/phase_f_core.py), [phase_f_followup_contract.py](../experiments/phase_f_followup_contract.py).

---

## 1. Pre-Committed Pass/Fail Bars (Identical to Phase F.2 `F3.1–F3.3`, Fresh Seeds `666–670`)

Requires global determinism **`DET_F`: `bit_exact == True`** on repeated `seed = 666` replay, plus all three unchanged `F3` bars:

| Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`F-F3.1`** | Emergent operator-response typing & unlabeled `EmergentDomainBOCPD` routing + drift switch | `category_mistake_recall >= 0.90` (`5/5`), `valid_query_accept_rate >= 0.90` (`5/5`), `emergent_domain_bocpd_route_acc >= 0.90` (`5/5`, beating `global_trust_no_type_buckets` by `>= +0.30` `5/5`), and `post_drift_switch_acc >= 0.90` (`5/5`) |
| **`F-F3.2`** | GLAD lure-aware Sybil defense on real CSLB prototype misconceptions vs. uniform Dong | `lure_aware_indep_misconception_copy_prob <= 0.40` (`5/5`, vs. `uniform_dong >= 0.90` `5/5`) AND `lure_aware_rare_sybil_copy_prob >= 0.95` (`5/5`) |
| **`F-F3.3`** | Reversible `eq` synonym preservation, homonym/C3 splits & zero-crutch `SelfBuiltEVOI` | `synonyms_preserved_rate == 1.0` (`5/5`), `reversible_homonym_clean_split_rate == 1.0` (`5/5`, vs. `0.0` irreversible), `reversible_c3_retract_split_rate == 1.0` (`5/5`, vs. `0.0` irreversible), and `self_built_evoi.decision_accuracy >= 0.95` (`5/5`) |

---

## 2. Results (Executed 2026-11-30, Fresh Seeds `666–670`)

- **Verdict:** **`F_F3_VERDICT = CONFIRMED` (`3/3` bars PASS `5/5`)** | **`DET_F_bit_exact = True`**.
- **Provenance & hashes:**
  - Frozen contract SHA-256 at execution: `c7ceb75427e9d3ccde937c17e4641bfe6a322f99972b088d851e11c52ac031c6`
  - Scientific JSON SHA-256 (verified byte-for-byte on readback): `0e7701eec9a30283d4fa3c6e0c39fb12a61a1947d7eafc01624ec7c0e09356b5`
  - Artifacts: [phase-f-followup-contract.json.gz](../reports/phase-f-followup-contract.json.gz) and [phase-f-followup-contract-runtime.json](../reports/phase-f-followup-contract-runtime.json).
- **Computation:** **`3.08 s` wall** across `5` parallel single-thread CPU workers (**`9.18 s` aggregate worker CPU**, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`, `torch_num_threads=1`, `peak_cuda_bytes: null`), max worker peak RSS **`316.68 MiB`**.

| Seed | `F-F3.1` Cat / Val / BOCPD (vs Glob) / Drift | `F-F3.2` Lure (Indep / Sybil / Unif) | `F-F3.3` Eq (Hom / C3) / EVOI |
|---:|---|---|---|
| `666` | `1.000 / 1.000 / 1.000 (0.500) / 0.950` | `0.266 / 1.000 / 1.000` | `1.00 / 1.00 / 1.00` |
| `667` | `1.000 / 1.000 / 1.000 (0.500) / 1.000` | `0.312 / 1.000 / 1.000` | `1.00 / 1.00 / 1.00` |
| `668` | `1.000 / 1.000 / 1.000 (0.500) / 1.000` | `0.245 / 1.000 / 1.000` | `1.00 / 1.00 / 1.00` |
| `669` | `1.000 / 0.958 / 0.975 (0.500) / 1.000` | `0.259 / 1.000 / 1.000` | `1.00 / 1.00 / 1.00` |
| `670` | `1.000 / 0.917 / 1.000 (0.500) / 1.000` | `0.276 / 1.000 / 1.000` | `1.00 / 1.00 / 1.00` |

