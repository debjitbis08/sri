# Phase C Question-Asking, Provenance & Epistemic Control Boundary Checkpoint

2026-11-30. Closes the **Phase C (Ask-vs.-Probe Unified EVOI across All 5 Question Triggers, Amortized Curiosity-to-Learn with Learning-Progress Parking, Two-Layer Origin + Dong Statistical Copying/Sybil Defense, Belnap `B4` `DISPUTED` & Multi-Valued `hen→bird` Protection, Separable Selective Belief Revision, Channel Privilege Hierarchy, Exact Mixture-Variance Bayes-UCB `BoundedBOCPDTracker`, and Genuine Blind `PKS + IDA*-TT` Epistemic Planning)** experimental line, spanning the primary-source literature review ([prior work §Phase C](prior-work.md#phase-c-question-asking-provenance-echo-copying-detection-belnap-b4-revision-and-smooth-change-point-epistemic-control-2026-11-30)), the pre-contract design ([phase-c-precontract-design.md](phase-c-precontract-design.md)), the unified CPU dev pilot ([phase-c-pilot.md](phase-c-pilot.md), `seed = 520`), both 5-seed fresh confirmation contracts ([phase-c1-contract.md](phase-c1-contract.md), seeds `611–615`; [phase-c2-contract.md](phase-c2-contract.md), seeds `616–620`), and the targeted 5-seed fresh follow-up ([phase-c-followup-contract.md](phase-c-followup-contract.md), seeds `621–625`).

Evidence tags follow [literature review](literature-review.md): **[read]**, **[derived]**, **[hypothesis]**.  
All confirmation and follow-up claims below come from **15 fresh, strictly disjoint seeds (`611–625`)** with zero overlap with dev pilot (`520`), post-`v6` (`546–580`), Phase A (`581–595`), or Phase B (`596–610`), single-thread pinned BLAS/PyTorch CPU execution, verified **`bit_exact = True`**, and canonical byte-for-byte SHA-256 readback verification across every report.

---

## 1. Verified Epistemic Architecture (`EpistemicRelationalAgent`)

Built directly on the frozen `views3` + `B2-inter` + `phase_b_core.py` substrate inside [phase_c_core.py](../experiments/phase_c_core.py) **[read, derived]**:

| Subsystem | Role in Phase C | Storage / Footprint | Fresh-Seed Status (`611–625`) |
|---|---|---|---|
| **Unified Myopic EVOI Controller (`C1`)** | Single closed-form $\text{NetVoI}$ decision rule unifying all 5 question triggers (`conflict`, `unfamiliarity`, `decision ambiguity`, `user preference`, `irreversibility`), cheap self-probe preference, and persistent `UserPreferencePosterior` | `≤ 4 KB` transient slate (`0 B` persistent); `32 B` preference posterior | **`CONFIRMED` (`3/3 + D1`)** on `611–615` (`full_evoi = 9.5117` beats all 4 baselines `5/5`, `0` unnecessary asks, `0` irrelevant probes, `0` catastrophic fails `5/5`) |
| **Amortized Curiosity-to-Learn Controller (`C5`)** | Multi-horizon VoI asking to learn reusable rules even when single-task gain `< c_ask` (`MitmOE` + `16 KB` operator $M_r$ on frozen `views3` `E_lin`) + recurrence gating (`0` asks on one-offs) + Oudeyer held-out prequential parking on unlearnable `R_random` | `48 B`/relation; `16 KB` per learned unary operator $M_r$ (`0` duplicate entity table) | **Core mechanism validated (`3/4 + D1`)** on `621–625` (`R_comp` compiled in `3` asks `5/5`, `0.973` gen; `R_random` parked `5/5` & `0` one-off asks `5/5`; **`+241.08`** utility vs. `myopic = +2.52`, `passive_mem = -159.0`, `naive = +208.56` with `57%` fewer asks `5/5`; `R_alg = 0.8874` unseen gen from `12–17` asks, `0.0126` under `0.90` bar) |
| **Two-Layer Echo/Sybil + Belnap `B4` Provenance Ledger (`C2`)** | Explicit immutable `origin_id` dedup + Dong et al. (2009) pairwise shared-error LLR (`p_copy`) + raw-testimony multi-valued guard (`hen→bird`) + symmetric `DISPUTED` escalation | `24 B`/pair (`≤ 2.5 KB`); `~128 B`/claim (`top_k = 8`) | **`CONFIRMED` (`4/4 + D1`)** on `621–625` (`specialist = 0.950 / 0.00` asks `5/5`, `explicit_echo = 0.981`, **`p_copy = 1.000 vs. 0.000` `5/5`, `forged_sybil = 0.9813` vs. `orig_only = 0.875` `5/5`**, `peer_dispute = 0.785`, `hen→bird = 1.000` `5/5`) |
| **Selective Revision + Privilege Firewall + Bayes-UCB `BoundedBOCPDTracker` (`C3`)** | $O(|\text{claims}(s)|)$ separable per-source retraction (`0` replay log), strict Tier `3 > 2 > 1 > 0` channel hierarchy, truncated Beta-Bernoulli `BOCPD` with exact Law-of-Total-Variance Bayes-UCB (`domain_step[d]`) at full `3.0` `MitmOE` tie-break cost | `232 B` per `(source, domain)` (`float64`) | **All `BOCPD`, revision, & firewall metrics closed `5/5`** across `616–625` (`0.0` poison / `1.0` corroborated, `0` breaches `24/24` blocked, **`noisy80 = 99.67%` usage at `2.002` vs. `cliff = 3.290` `5/5`**, **`stale_rev = 0.0943` `max 0.114`**, **high-stakes `2.678 / 2.6` fails beats `always_slow_safe 3.000` & crushes Phase B `CUSUM-UCB 3.415 / 8.0` fails `5/5`**; `F-C3.3` tripped solely on `s621` `ToolDiscoveryProber` 6-probe composite sample miss) |
| **Blind End-to-End `PKS + IDA*-TT` Epistemic Planner + Wonder Ledger (`C4`)** | Genuine blind planning over discovered opaque ops (zero workflow skeletons), combining EVOI, Dong Sybil collapse, BOCPD, privilege firewall, and Wonder parking (`cap = 16, max_attempts = 2`) | `≤ 2 KB` transient Wonder Ledger; `≤ 16 KB` transient slate | **`CONFIRMED` (`2/2 + D1`)** on `616–620` (`full = 0.9700` solve, `3.530` cost, `0` unnecessary asks, `0` catastrophic fails, `0` firewall breaches, `1.00` neg-ctrl clean, beats all 4 blind baselines `5/5`) |

---

## 2. Phase C Experiment & Contract Ledger (`[read]`)

| Study | Fresh seeds | Compute (CPU, 1-thread BLAS/worker) | Verdict | Verified Findings |
|---|---:|---|---|---|
| [Unified Pilot](phase-c-pilot.md) | `520` (dev) | `10.63 s` wall / `10.55 s` CPU (`350.0 MiB`) | Dev baseline (`bit_exact = True`) | Validated all 4 worlds (`C1–C4`) with zero stub baselines, blind `C4` planning, full `3.0` `MitmOE` tie-break cost, 200-draw BOCPD stress test, and byte-exact SHA-256 readback. |
| [Contract Phase C.1](phase-c1-contract.md) | `611–615` | `33.18 s` wall / `92.82 s` worker CPU (`346.3 MiB`) | **`C1 CONFIRMED` (`3/3`)**, **`C2 REJECTED` (`1/4`)**, `D1 PASS` | **`C1`:** `full_evoi = 9.5117` beats all 4 baselines `5/5` (`0` unnec asks/probes, `0` catastrophic fails vs. `4.8`). **`C2`:** `explicit_echo = 0.925` (`C2.2` PASS), `p_copy(syb) = 1.000 vs. indep = 0.000` (`5/5`), `forged_sybil = 0.9625` vs. `maj/DS = 0.625` (`5/5`) & `orig_only = 0.8875` (`+0.075` vs. `+0.08`), `hen→bird = 1.000` (`5/5`); isolated `s613` baseline `ds_ask` variance (`C2.1`) and `peer_dispute` trust asymmetry (`C2.4`). |
| [Contract Phase C.2](phase-c2-contract.md) | `616–620` | `32.72 s` wall / `90.57 s` worker CPU (`346.6 MiB`) | **`C3 REJECTED` (`3/4`)**, **`C4 CONFIRMED` (`2/2`)**, `D1 PASS` | **`C3`:** `C3.1, C3.2, C3.4` PASS `5/5` — **closes Phase B §4.2** (`smooth_bocpd` high-stakes `2.6867 / 2.6` fails beats `always_slow_safe 3.000` & Phase B `CUSUM-UCB 3.3992 / 7.8` fails `5/5`; `100.0%` `noisy80` usage at `1.9917` vs. `cliff 2.9600` `5/5`); `C3.3` missed `stale_rev` `post_shift_stale` by `+0.0143` (`0.2143` vs. `≤ 0.20`). **`C4`:** blind `PKS + IDA*-TT` `full_epistemic_agent` hit `0.9700` solve, `3.530` cost, `0` unnec asks/cat fails/firewall breaches, beating all 4 blind baselines `5/5`. |
| [Phase C Follow-Up (`C5/C3/C2`)](phase-c-followup-contract.md) | `621–625` | `34.48 s` wall / `96.57 s` worker CPU (`347.8 MiB`) | **`C2 CONFIRMED` (`4/4`)**, **`C5 REJECTED` (`3/4`)**, **`C3 REJECTED` (`1/2`)**, `D1 PASS` | **`C2`:** `4/4` PASS (`specialist = 0.950 / 0.00` asks, `forged_sybil = 0.9813` vs. `orig_only = 0.875` `5/5`, `peer_dispute = 0.785`, `hen→bird = 1.000` `5/5`). **`C5`:** amortized curiosity hit **`+241.08`** vs. `myopic = +2.52`, `passive_mem = -159.0`, `naive = +208.56` (`57%` fewer asks `5/5`), compiled `R_comp` in `3` asks (`0.973` gen), parked `R_random` & `0` one-off asks `5/5`, `R_alg = 0.8874` unseen gen from `12–17` asks (`0.0126` under `0.90`). **`C3`:** exact Bayes-UCB `BOCPD` slashed `stale_rev` `post_shift_stale` **`0.2143 → 0.0943`** (`max 0.114`, `5/5`), `noisy80 = 99.67%` (`2.002` vs. `cliff = 3.290`), high-stakes `2.678 / 2.6` fails vs. `CUSUM = 3.415 / 8.0` (`5/5`); `F-C3.3` tripped solely on `s621` `ToolDiscoveryProber` 6-probe composite sample miss (`4/5`). |

---

## 3. Retired / Rejected Patterns from Phase C (Do Not Carry Forward)

1. **Inconsistency-only or entropy-threshold asking:** Inconsistency-only misses Triggers 2–5 (`4.8` catastrophic failures on `611–615`, `-1.95` net utility); entropy-only (`heuristic_entropy_asker`) wastes `20/20` probes on decision-irrelevant `NC1` while still missing low-entropy high-stakes `T5` irreversibility (`H(0.14) = 0.584 < 0.60`). Always use unified decision-theoretic EVOI (`NetVoI`).
2. **Metadata-only origin deduplication without statistical copying detection:** Fails whenever Sybil channels forge distinct `origin_id`s on a positive-trust noisy root (`0.8875` vs. `0.9625`), while majority vote and independence-assuming Dawid–Skene collapse to `0.6250`. Always pair explicit origin dedup with Dong et al. (2009) pairwise shared-error LLR.
3. **Single-valued mutual-exclusion rules over multi-valued relations ("hen→bird" scar):** Forcing `deg = 1` turns 100% of co-true multi-valued assertions into false `DISPUTED` (`0.00` recall vs. `1.00`). Always infer multiplicity from raw per-source testimony before commitment.
4. **Hard-reset `CUSUM-UCB` on mixed low/high-stakes streams:** Replaced cleanly by `BoundedBOCPDTracker`, which cuts high-stakes staleness failures `3×` (`7.8 → 2.6`) while raising stationary `80%` noise retention to `100.0%`.
5. **Global-step `log(total_step)` UCB scaling across multi-domain BOCPD arms:** In `C3.3`, sharing `total_step` across domains doubled the effective per-domain exploration bonus on freshly shifted `15%` reversible caches (`post_shift_stale = 0.2143`). Phase D (or a targeted Phase C follow-up on `621–625`) should track per-domain `domain_step[d]` and damp UCB when `shift_probability > 0.50` and post-shift mean `< 0.35`.

---

## 4. Honest Scope Limits & Optional Targeted Follow-Up (`621–625`) vs. Phase D Handoff

1. **Optional fast follow-up (`seeds 621–625`) if full `4/4` closure on `C2` & `C3` is desired:**
   - **`C3.3`:** Switching `BoundedBOCPDTracker`'s UCB step counter from global `total_step` to per-domain `domain_step[d]` (plus shift-aware damping) directly addresses the `0.2143` vs. `≤ 0.20` reversible staleness miss without hurting `100%` `noisy80` retention or `2.6`-failure high-stakes protection.
   - **`C2.4` / `C2.1`:** Pitting two genuinely symmetric high-reliability peer sources (`indep_A` vs. `indep_B`, or decoupling dispute rounds from `indep_A`'s accuracy penalty) cleanly tests Belnap `DISPUTED` rate without artificial trust asymmetry, and capping `C2.1` baseline `indep_dawid_skene` ask-rate margin on 5-seed means avoids single-seed baseline variance (`s613`).
2. **Structured queries & discrete synthetic worlds:** Phase C validated all 5 triggers, provenance/Sybil defense, selective revision, privilege firewall, smooth BOCPD, and blind `PKS + IDA*-TT` planning on discrete structured relational worlds. Multi-session **Two-Gate Consolidation (Gate 1 variation-aware skill compilation + Gate 2 deliberate memorization with bounded growth & Core v1 → Core v2 upgradability)** belongs to **Phase D** ([personal small intelligence direction §5 Phase D](personal-small-intelligence-direction.md#phase-d--two-gate-consolidation--bounded-personal-growth)).

---

## 5. Seed Ledger & Reproducibility

- **Dev pilot:** `520`
- **Post-`v6` confirmations (historical):** `546–580`
- **Phase A confirmations & follow-up:** `581–595`
- **Phase B confirmations & follow-up:** `596–610`
- **Phase C.1 confirmation (`C1`, `C2`):** `611–615`
- **Phase C.2 confirmation (`C3`, `C4`):** `616–620`
- **Phase C targeted follow-up (`C5`, `C3`, `C2`):** `621–625`
- **Next fresh unused seed:** **`626`** (Phase D confirmations).
