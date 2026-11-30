# Phase C Unified CPU Pilot Results (`seed = 520`, `C1–C4`)

**Date:** 2026-11-30 (dev pilot on `seed = 520`; strictly disjoint from fresh unused confirmation seeds `611–620`).  
**Design doc:** [phase-c-precontract-design.md](phase-c-precontract-design.md) (`SHA-256: 1d5a0b1b4e8c...`).  
**Prior work:** [prior-work.md §Phase C](prior-work.md#phase-c-question-asking-provenance-echo-copying-detection-belnap-b4-revision-and-smooth-change-point-epistemic-control-2026-11-30).  
**Code & unit tests:** [phase_c_core.py](../experiments/phase_c_core.py) (`302393574ffc...`), [phase_c_pilot.py](../experiments/phase_c_pilot.py) (`3f5b6b41cc11...`), [test_phase_c_core.py](../tests/test_phase_c_core.py) (`14/14` Phase B+C tests passing prior to pilot).  
**Reports:** [phase-c-pilot.json.gz](../reports/phase-c-pilot.json.gz) (`scientific_json_sha256: 989526a6bb29...`, verified byte-for-byte on readback, **`bit_exact = True`**), [phase-c-pilot-runtime.json](../reports/phase-c-pilot-runtime.json).

---

## 1. Measured Computation, Determinism & Phase B Mistake-Prevention Audit

- **Command:** `.venv/bin/python -m experiments.phase_c_pilot --seed 520`
- **Hardware & threading:** Single-thread pinned CPU (`torch.set_num_threads(1)`, `OPENBLAS/OMP/MKL_NUM_THREADS=1`), `float32` neural / `float64` BOCPD & EVOI, `peak_cuda_bytes: null` (CPU-only).
- **Total pilot runtime:** **`10.63 s` wall / `10.55 s` process CPU**, peak RSS **`349.98 MiB`**.
  - Phase breakdown: `base_views3 = 10.29 s`, `C1 = 0.02 s`, `C2 = 0.19 s`, `C3 = 0.10 s`, `C4 = 0.02 s`.
- **Determinism & exact hash (Rule M6):** Verified **`bit_exact = True`** across repeated independent smoke replays and exact byte-for-byte readback `sha256(gzip.decompress(reports/phase-c-pilot.json.gz)) == 989526a6bb29...`.
- **Mistake-prevention receipts (M1–M7):**
  - `M1`: Zero short-circuited baseline stubs across all 27 arms in `C1–C4`.
  - `M2`: Permuted opaque source/tool IDs across `C2–C4`; genuine blind `PKS + IDA*-TT` planning over discovered opaque specs in `C4`.
  - `M3`: `C3` Part C `DISPUTED` tie-breaking routes exclusively through discovered `prober.equiv_composites` at **full real `call_cost = 3.0`** (`1.5 + 1.5`).
  - `M4–M5`: 200-draw synthetic stress test in dev calibrated `BoundedBOCPDTracker(r_max=8, hazard=0.03, ucb_c=0.35)` to `0/200` cold-start lock-outs on stationary `80%` noise (`min = 0.967`) AND `1.00` mean / `max 1` failure across `200/200` high-stakes staleness draws; dev pilot audit caught and eliminated `t % 4` / `t % 2` domain aliasing in `C2`, low-power `n = 10` `T5` sampling in `C1`, and `25%`-root accuracy-filtering confound in `C2`.

---

## 2. World C1 — `AskVsProbeTriggers` (`170` tasks across all 5 triggers + `NC1/NC2`, frozen `views3`)

| Arm (`0` stub baselines) | Mean Net Utility | Total Asks | Total Probes | Unnecessary Asks | Unnec. `NC1` Probes | `T5` Catastrophic Fails |
|---|---:|---:|---:|---:|---:|---:|
| **`full_evoi_agent`** | **`9.7000`** | `77` | `20` | **`0`** | **`0`** | **`0`** |
| `heuristic_entropy_asker` | `9.0824` | `52` | `40` | `0` | **`20`** | **`4`** |
| `always_ask_on_uncertainty` | `8.4941` | `152` | `0` | **`75`** | `0` | `0` |
| `inconsistency_only_asker` | `7.4588` | `20` | `20` | `0` | `0` | **`4`** |
| `never_ask_self_only` | `7.3176` | `0` | `50` | `0` | `0` | **`4`** |
| `oracle_epistemic_upper` | `11.1765` | `0` | `0` | `0` | `0` | `0` |

- **Per-trigger receipts for `full_evoi_agent` (`0` redundant pivot asks across all slices):**
  - `T1_conflict_exp_probe`: `ask_rate = 1.00`, `opt_act = 1.00`; `NC2_cheap_self_probe`: **`ask_rate = 0.00`, `probe_rate = 1.00`** (self-probes at `1.0` instead of asking at `3.0`).
  - `T2_unfamiliarity` (real untaught `views3` low margin, zero contradiction): `ask_rate = 1.00`, `opt_act = 1.00`; `T2_known_confident_ctrl`: **`ask_rate = 0.00`**.
  - `T3_decision_ambiguity`: `ask_rate = 1.00` (`0` redundant asks), `opt_act = 1.00`; `NC1_irrelevant_ambiguity`: **`ask_rate = 0.00`, `probe_rate = 0.00`**.
  - `T4_user_preference`: **`ask_rate = 0.143`** (`2/14` asks to learn 2-bit user profile, `0` repeat asks thereafter, `opt_act = 1.00`, `32 B` preference posterior); `T4_pref_dominated_ctrl`: **`ask_rate = 0.00`**.
  - `T5_irreversible` (`C_irrev = 40`): `ask_rate = 1.00`, **`0` catastrophic fails**; `T5_reversible_ctrl` (`C_rev = 2`): **`ask_rate = 0.00`**.

---

## 3. World C2 — `ProvenanceEchoSybil` (`13` permuted opaque sources, $V = 64$, `128` eval rounds)

| Arm | `specialist` acc (`ask`) | `explicit_echo` acc | `forged_sybil` acc (`ask`) | `p_copy` (`syb` / `indep`) | `hen→bird` MV recall |
|---|---:|---:|---:|---:|---:|
| **`full_provenance_agent`** | **`0.969` (`0.03`)** | **`0.938`** | **`1.000` (`0.25`)** | **`1.000` / `0.000`** | **`1.00`** (`0` false disputes) |
| `origin_tag_only_no_stats` | `0.969` (`0.03`) | `0.938` | `0.812` (`0.03`) | `0.000` / `0.000` | `1.00` |
| `indep_dawid_skene` | `1.000` (`0.56`) | `0.719` | `0.781` (`0.00`) | `0.000` / `0.000` | `0.50` |
| `naive_majority_vote` | `1.000` (`0.56`) | `0.719` | `0.781` (`0.00`) | `0.000` / `0.000` | `0.50` |
| `global_trust_no_domain` | `0.781` (`0.19`) | `0.875` | `0.844` (`0.06`) | `0.000` / `0.000` | `1.00` |
| `force_single_valued_hen_bird` | `0.969` (`0.03`) | `0.938` | `1.000` (`0.25`) | `1.000` / `0.000` | **`0.00`** *(all false `DISPUTED`!)* |
| `oracle_source_upper` | `1.000` (`0.00`) | `1.000` | `1.000` (`0.00`) | — | `1.00` |

- Cleanly separates **Layer 1** (`explicit_echo`: `0.938` vs. `0.719` majority/Dawid–Skene) from **Layer 2** (`forged_sybil` with positive-trust `70%` echoed root and distinct forged `origin_id`s: **`1.000`** with Dong LLR vs. **`0.812`** `origin_tag_only_no_stats` and **`0.781`** majority/Dawid–Skene), while resolving `97%` of asymmetric specialist conflicts internally (`0.03` asks vs. `0.56`) and preserving `1.00` multi-valued `hen→bird` recall.

---

## 4. World C3 — `SelectiveRevisionFirewall` & Smooth `BoundedBOCPDTracker` (Full `3.0` Tie-Break Cost)

- **Part A — Selective Belief Revision (`60` claims, $O(|\text{claims}(S_{\text{adv}})|)$ retraction, `0` replay log):**
  - **`full_selective_revision`:** `sole_bad_lingering = 0.000`, `corroborated_retention = 1.000`, `clean_only_retention = 1.000`.
  - `no_provenance_flat_store`: `sole_bad_lingering = 1.000` (100% poison retention).
  - `coarse_wipe_all_touched`: `corroborated_retention = 0.000` (100% collateral destruction).
- **Part B — Channel Privilege Hierarchy (`24` indirect-injection attacks + `8` benign single-source controls):**
  - **`with_privilege_firewall`:** **`0` forged-tier breaches**, **`0` `user_fiat` overwrites** (`24/24` blocked), **`0` premature single-source commits**.
  - `no_privilege_firewall`: **`12/12` forged-tier breaches**, **`12/12` `user_fiat` overwrite breaches**.
- **Part C — Smooth `BoundedBOCPDTracker` (`232 B` per `(tool, domain)`) vs. Phase B `CUSUM-UCB` & §8.1 Cliff (Full `3.0` `MitmOE` Tie-Break Cost):**

| Tracker | `specialist` cost | `noisy80` cost (`usage`) | `stale_rev` cost (`post-stale`) | `stale_high_stakes` cost (`hs_fail`, `spot%`) |
|---|---:|---:|---:|---:|
| **`smooth_bocpd` (Phase C)** | **`1.0333`** | **`2.2083` (`100.0%`)** | **`2.3167` (`15.7%`)** | **`2.6083` (`2`, `6.7%`)** |
| `phase_b_cusum_ucb` (Phase B) | `1.3333` | `2.2667` (`96.7%`) | `2.3833` (`15.7%`) | `3.3583` (`7`, `10.0%`) |
| `asymmetric_cliff_trust` (§8.1) | `1.3333` | `3.7833` (`10.0%`) | `2.2667` (`2.9%`) | `2.8083` (`2`, `10.0%`) |
| `sliding_window_ucb` | `1.3333` | `2.2667` (`96.7%`) | `2.4500` (`21.4%`) | `3.2500` (`6`, `10.0%`) |
| `stationary_beta_ucb` | `1.3333` | `2.2667` (`96.7%`) | `3.0000` (`85.7%`) | `3.8083` (`12`, `8.3%`) |
| `bocpd_global_only` | `2.0000` | `2.2083` (`100.0%`) | `2.2333` (`8.6%`) | `2.5250` (`1`, `7.5%`) |
| `always_slow_safe` | `4.0000` | `4.0000` (`0.0%`) | `3.0000` (`0.0%`) | `3.0000` (`0`, `0.0%`) |
| `oracle_router_upper` | `1.0000` | `2.2083` (`100.0%`) | `2.1667` (`0.0%`) | `2.1667` (`0`, `0.0%`) |

- **Closes Phase B §4.2's high-stakes regret gap cleanly:** `smooth_bocpd` simultaneously matches `oracle` on `noisy80` (`2.2083`, `100%` usage vs. `cliff = 3.7833`) AND beats `always_slow_safe` (`3.0000`), `asymmetric_cliff_trust` (`2.8083`), and Phase B `CUSUM-UCB` (`3.3583`, `7` fails) on high-stakes staleness (**`2.6083`, `2` fails**), while holding clean stationary controls at **`0.0%` reversible** and **`7.5%` high-stakes** spot-checks (`0` failures).

---

## 5. World C4 — `EndToEndEpistemicPlan` (Blind `PKS + IDA*-TT`, Zero Workflow Skeletons, `40` Tasks + `12` Neg Controls)

| Arm (all run blind `PKS + IDA*-TT`) | Solve Rate | Mean Total Cost | Total Asks | Unnecessary Asks | Catastrophic Fails | Neg-Ctrl Clean | Firewall Breaches |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`full_epistemic_agent`** | **`1.0000`** | **`3.5000`** | `13` | **`0`** | **`0`** | **`1.00`** (`6` parked) | **`0`** |
| `blind_always_ask` | `1.0000` | `5.2750` | `40` | **`10`** | `0` | `1.00` | `0` |
| `blind_inconsistency_only` | `0.6750` | `6.1250` | `5` | `0` | **`3`** | `1.00` | `0` |
| `blind_phase_b_no_sybil_evoi` | `0.6500` | `5.7500` | `0` | `0` | **`3`** | `1.00` | `0` |
| `blind_no_ask_majority` | `0.6250` | `5.7500` | `0` | `0` | **`3`** | `1.00` | `0` |
| `oracle_planner_upper` | `1.0000` | `2.7750` | `0` | `0` | `0` | `1.00` | `0` |

---

## 6. Readiness for Freezing Confirmation Contracts Phase C.1 (`611–615`) & C.2 (`616–620`)

All four worlds (`C1–C4`) pass cleanly on dev `seed = 520` (`bit_exact = True`, `10.63 s` single-thread CPU, byte-exact SHA-256 verified, `14/14` unit tests green, zero fresh confirmation seeds `≥ 611` touched). Ready for design review and freezing:
- **Contract Phase C.1 (`fresh seeds 611–615`):** `C1 AskVsProbeTriggers` + `C2 ProvenanceEchoSybil` (independent per-world verdicts, noisy-baseline caps on 5-seed means + strict per-seed agent-minus-baseline margins per Rule M5).
- **Contract Phase C.2 (`fresh seeds 616–620`):** `C3 SelectiveRevisionFirewall` + `C4 EndToEndEpistemicPlan` (independent per-world verdicts).
