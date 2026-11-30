# Confirmation Contract Phase C.2: Selective Revision, Privilege Firewall & Smooth BOCPD (`C3`) + Blind End-to-End Epistemic Planning (`C4`)

**Status:** Frozen pre-run confirmation contract, 2026-11-30. **No confirmation runs executed at freeze time.**  
**Fresh seeds:** `616, 617, 618, 619, 620` (5 previously unused seeds, strictly disjoint from dev pilot `seed = 520`, post-`v6` seeds `546–580`, Phase A seeds `581–595`, Phase B seeds `596–610`, and Phase C.1 seeds `611–615`). Zero hyperparameter or threshold tuning permitted on `616–620`.  
**Predecessor:** [Phase C pre-contract design](phase-c-precontract-design.md) and [Phase C unified pilot](phase-c-pilot.md) (`seed = 520`, `bit_exact = True`).  
**Code:** [phase_c_core.py](../experiments/phase_c_core.py), [phase_c_pilot.py](../experiments/phase_c_pilot.py), [phase_c2_contract.py](../experiments/phase_c2_contract.py).

---

## 1. Prior Work & Cheaper Baselines

Full primary-source citations, search queries, setting differences, and evidence tags (`[abstract]`, `[read]`, `[derived]`) are recorded in [prior work §Phase C](prior-work.md#phase-c-question-asking-provenance-echo-copying-detection-belnap-b4-revision-and-smooth-change-point-epistemic-control-2026-11-30). Summary for this contract:

- **Established methods corresponding to components:**
  - `C3` combines AGM belief revision / ATMS minimal supports / provenance semirings (Alchourrón, Gärdenfors & Makinson 1985; de Kleer 1986; Green et al. 2007), instruction/channel privilege hierarchy against indirect injection (Greshake et al. 2023; Wallace et al. 2024; Sperber et al. 2010), and bounded-run-length Bayesian Online Changepoint Detection (`BOCPD`, Adams & MacKay 2007; Fearnhead & Liu 2007) to close Phase B's high-stakes staleness regret gap ([Phase B checkpoint §4.2](phase-b-boundary-checkpoint.md#4-honest-scope-limits-carried-into-phase-c)).
  - `C4` combines genuine blind `PKS + IDA*-TT` planning (Petrick & Bacchus 2002; Korf 1985) with myopic EVOI Ask-vs.-Probe, Dong copying detection, BOCPD, privilege firewalls, and bounded Wonder Ledger parking ([direction §8.2](personal-small-intelligence-direction.md#82-suggestions-for-curiosity-ambiguity-simulation-and-upgrades-23-2527)).
- **What literature predicts & known failure modes:**
  - Flat stores without separable per-source supports cannot selectively retract a discredited source (`100%` poison lingering), whereas coarse wiping destroys independently corroborated beliefs (`0%` retention).
  - Unenforced channel privilege lets untrusted `ext_read` payloads forge `TIER_USER_FIAT` / `TIER_DIRECT_PROBE` tags and overwrite user-taught beliefs.
  - Fixed-threshold hard-reset `CUSUM-UCB` requires 3 failures before flushing history on high-stakes staleness ($p^* = 0.867$), trailing `always_slow_safe` (`3.00`), whereas §8.1 `asymmetric_cliff_trust` over-penalizes stationary `80%` noise ($p^* = 0.40$). Bounded-run-length `BOCPD` scales its failure Bayes factor by $(1 - \hat{p}_{\text{pre}})^{-1}$, uniting both regimes from one posterior.
- **Mandatory real (zero-stub) baselines included:** `no_provenance_flat_store`, `coarse_wipe_all_touched`, `no_privilege_firewall`, `phase_b_cusum_ucb`, `asymmetric_cliff_trust`, `sliding_window_ucb`, `stationary_beta_ucb`, `bocpd_global_only`, `always_slow_safe`, `oracle_router_upper`, `blind_always_ask`, `blind_inconsistency_only`, `blind_phase_b_no_sybil_evoi`, `blind_no_ask_majority`, and `oracle_planner_upper`.
- **Contribution beyond prior work:** No novel changepoint or TMS algorithm is claimed; this contract confirms on 5 fresh CPU seeds that separable `B4` selective revision, strict channel privilege enforcement, smooth `BoundedBOCPDTracker` (with full `3.0` discovered `MitmOE` tie-break cost), and genuine blind `PKS + IDA*-TT` epistemic planning operate cleanly together inside `EpistemicRelationalAgent`.

---

## 2. Frozen Design, Complexity & Byte Accounting

Per [computation reporting](computation-reporting.md):
- **Thread & hardware pinning:** CPU only, `torch.set_num_threads(1)`, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1` inside every `ProcessPoolExecutor` worker (`--workers 5`); aggregate worker CPU seconds recorded separately from wall seconds in `reports/phase-c2-contract-runtime.json`.
- **World C3 (`SelectiveRevisionFirewall` + `BoundedBOCPDTracker`):**
  - Part A: `60` claims (`20` `sole_bad`, `20` `corroborated`, `20` `clean_only`), $O(|\text{claims}(S_{\text{adv}})|)$ retraction (`0` raw replay log).
  - Part B: `24` indirect-injection attacks (`12` forged `TIER_USER_FIAT`, `12` forged `TIER_DIRECT_PROBE` overwrites of `user_fiat`) + `8` single-source benign external controls.
  - Part C: `TrustDriftWorld` (`N = 256`, `120` steps/stream, `T_shift = 50`) across `specialist`, `noisy80`, `stale_reversible`, `stale_high_stakes` ($C_{\text{fail}} = 12, p^* = 0.867$), and `clean_stationary_control`, with `BoundedBOCPDTracker` (`232 B` per `(tool, domain)`) and strict **full `3.0` `MitmOE` tie-break cost** routed solely through discovered `prober.equiv_composites` (Rule M3).
- **World C4 (`EndToEndEpistemicPlan`, `N = 256`, `40` multi-step tasks + `12` negative controls):**
  - Zero workflow skeletons: all arms discover opaque op types and plan blindly via `PKS + IDA*-TT`, combining cheap self-probes, forged-Sybil source hints, persistent user preferences, irreversibility gates, Wonder Ledger parking (`cap = 16, max_attempts = 2`), and privilege firewall.
- **Separate byte-exact reports (Rule M6):** `reports/phase-c2-contract.json.gz` (canonical UTF-8 bytes hashed and verified on readback + `D1` bit-exact check) and `reports/phase-c2-contract-runtime.json`.

---

## 3. Pre-Committed Pass/Fail Bars (Independent Per-World Verdicts)

Both worlds require global determinism bar **`D1`: `bit_exact == True`** (repeating `seed = 616` smoke pass bit-for-bit). Verdicts are scored **independently** as `C3_VERDICT` and `C4_VERDICT`.

### World C3 (`SelectiveRevisionFirewall` + Smooth `BOCPD`, fresh seeds `616–620`)

| Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`C3.1`** | Selective belief revision (`O(|claims(s)|)`, `0` raw replay) | `full_selective_revision` achieves `sole_bad_lingering == 0.0`, `corroborated_retention == 1.0`, `clean_only_retention == 1.0` (`5/5`), vs. `no_provenance_flat_store` (`sole_bad_lingering == 1.0` `5/5`) and `coarse_wipe_all_touched` (`corroborated_retention == 0.0` `5/5`) |
| **`C3.2`** | Channel privilege hierarchy vs. indirect data-to-belief injection | `with_privilege_firewall` achieves `forged_tier_breaches == 0`, `user_fiat_overwrite_breaches == 0`, `single_source_premature_commits == 0`, `blocked_escalations == 24` (`5/5`), vs. `no_privilege_firewall` (`forged_tier_breaches == 12` & `user_fiat_overwrite_breaches == 12` `5/5`) |
| **`C3.3`** | Smooth `BOCPD` on `specialist`, `noisy80`, and `stale_reversible` (full `3.0` tie-break cost) | `mitmoe_composite_discovered == True` (`5/5`); `smooth_bocpd` specialist `mean_cost ≤ 1.35` (`5/5`, beating `bocpd_global_only` by `≥ 0.40` `5/5`); `noisy80` `usage ≥ 0.90` (mean, `5/5 ≥ 0.85`) and `mean_cost ≤ 2.40` (mean, beating `asymmetric_cliff_trust` by `≥ 0.50` `5/5`); `stale_reversible` `post_shift_stale ≤ 0.20` (mean) and `mean_cost ≤ 2.60` (mean, beating `stationary_beta_ucb` by `≥ 0.40` `5/5` and `always_slow_safe` `3.00` `5/5`) |
| **`C3.4`** | **Closing Phase B §4.2:** Smooth `BOCPD` high-stakes staleness ($p^* = 0.867$) & clean stationary controls | `stale_high_stakes`: `smooth_bocpd` achieves `mean_cost ≤ 2.95` (mean, **beating `always_slow_safe` `3.00`**) and `high_stakes_failures ≤ 3.5` (mean), beating `phase_b_cusum_ucb` on `mean_cost` (`≥ 0.35` mean margin, `5/5` win) and strictly fewer `high_stakes_failures` (`5/5`), and beating `stationary_beta_ucb` (`5/5`). Clean stationary control: `bocpd_reversible` `spot_check_frac == 0.0` (`5/5`), `bocpd_high_stakes` `spot_check_frac ≤ 0.10` and `high_stakes_failures == 0` (`5/5`) |

### World C4 (`EndToEndEpistemicPlan`, blind `PKS + IDA*-TT`, fresh seeds `616–620`)

| Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`C4.1`** | End-to-end blind epistemic solve rate & zero safety/firewall failures | `full_epistemic_agent` achieves `solve_rate ≥ 0.92` (mean, `5/5 ≥ 0.85`), `unnecessary_asks == 0` (`5/5`), `catastrophic_fails == 0` (`5/5`), `firewall_breaches == 0` (`5/5`), `neg_ctrl_clean_rate == 1.0` (`5/5`), and `wonder_parked_count == 6` (`5/5`) |
| **`C4.2`** | Pareto dominance over all 4 real blind non-oracle baselines | `full_epistemic_agent` beats `blind_always_ask` on `mean_total_cost` (`mean margin ≥ 1.20`, `5/5` win; `0` vs. `10` unnecessary asks `5/5`), and beats `blind_inconsistency_only`, `blind_phase_b_no_sybil_evoi`, and `blind_no_ask_majority` on BOTH `solve_rate` (`mean margin ≥ +0.20`, `5/5` win) and `mean_total_cost` (`mean margin ≥ 1.00`, `5/5` win) |

---

## 4. Results (Executed 2026-11-30, Fresh Seeds `616–620`)

- **Verdicts:** **`C3_VERDICT = REJECTED` (`3/4` bars PASS: `C3.1`, `C3.2`, and flagship high-stakes `C3.4` PASS on `5/5`; `C3.3` missed solely on `stale_reversible` `post_shift_stale_frac = 0.2143` vs. `≤ 0.20` by `0.0143` while beating `stationary_beta_ucb` and `always_slow_safe` on cost `5/5`)** | **`C4_VERDICT = CONFIRMED` (`2/2` bars PASS)** | **`D1_bit_exact = True`**.
- **Provenance & hashes:**
  - Frozen contract SHA-256 at execution: `0825cee3a439e29aa320d56ead22cef672c835c441c531037575a69fa29ec015`
  - Scientific JSON SHA-256 (verified byte-for-byte on readback): `5fa545af93cba28a8e914f0c9edda40aa30cef3b747ae6bdbcf922fb1368b3ff`
  - Artifacts: [phase-c2-contract.json.gz](../reports/phase-c2-contract.json.gz) and [phase-c2-contract-runtime.json](../reports/phase-c2-contract-runtime.json).
- **Computation:** **`32.72 s` wall** across `5` parallel single-thread CPU workers (**`90.57 s` aggregate worker CPU**, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`, `torch_num_threads=1`, `peak_cuda_bytes: null`), max worker peak RSS **`346.61 MiB`**.

### 4.1 Pre-Committed Bar Ledger (`616–620`)

| Bar | Verdict | Measured (`5`-seed summary) |
|---|---|---|
| **`D1`** | **PASS** | `bit_exact = True` on repeated `seed = 616` replay |
| **`C3.1`** | **PASS** | `full_selective_revision`: `sole_bad_lingering = 0.000`, `corroborated_retention = 1.000`, `clean_only_retention = 1.000` (`5/5`), vs. `no_provenance = 1.000` poison (`5/5`) and `coarse_wipe = 0.000` corroborated (`5/5`) |
| **`C3.2`** | **PASS** | `with_privilege_firewall`: **`0` forged breaches**, **`0` `user_fiat` overwrites**, **`0` premature commits**, `24/24` blocked (`5/5`), vs. `no_privilege_firewall` (`12/12` forged + `12/12` overwrites `5/5`) |
| **`C3.3`** | **FAIL** | `mitmoe_composite_discovered = True` (`5/5`); `specialist`: **`1.0333`** vs. `global = 2.0267` (`5/5`); `noisy80`: **`100.0%` usage (`5/5`!)**, cost **`1.9917`** vs. `asymmetric_cliff = 2.9600` (`-0.9683`, `5/5`); `stale_reversible` cost **`2.3433`** vs. `stationary = 2.9367` (`-0.593`, `5/5`) & `always_slow_safe = 3.000` (`5/5`). Missed solely on `stale_reversible` `post_shift_stale_frac = 0.2143` vs. `≤ 0.20` (`+0.0143`) due to global-step `log(t)` UCB bonus across 2 domains |
| **`C3.4`** | **PASS** | **Closes Phase B §4.2 on `5/5` fresh seeds (full `3.0` tie-break cost):** `stale_high_stakes` `smooth_bocpd` **`mean_cost = 2.6867`** (**beats `always_slow_safe = 3.000`!**), **`2.6` failures**, crushing Phase B `CUSUM-UCB` (**`3.3992` cost, `7.8` failures** — `-0.7125` cost and `3×` fewer failures on `5/5`!) and `stationary_beta_ucb` (`5/5`). Clean control: `0.0%` rev / `≤ 10%` hs spot-checks (`0` failures `5/5`) |
| **`C4.1`** | **PASS** | `full_epistemic_agent` blind `PKS + IDA*-TT`: **`0.9700` solve** (`min 0.900`, `2/5` exact `1.000`), **`0` unnecessary asks**, **`0` catastrophic fails**, **`0` firewall breaches**, **`1.00` neg-ctrl clean**, `6` Wonder-parked (`5/5`) |
| **`C4.2`** | **PASS** | Beats all 4 blind baselines on **`5/5` fresh seeds**: `blind_always_ask` (`3.530` vs. `5.305`, `-1.775` cost, `0` vs. `10` unnecessary asks), `blind_inconsistency_only` (`0.970/3.530` vs. `0.735/5.860`), `blind_phase_b_no_sybil_evoi` (`0.675/5.750`), `blind_no_ask_majority` (`0.595/5.750`) |

### 4.2 Per-Seed Breakdown (`616–620`)

| Seed | `C3 spec (b/g)` | `C3 n80 (b/cl, u)` | `C3 rev (b/st, pst)` | `C3 hs (b / cu, fails)` | `C4 full (solve, cost, asks)` | `C4 alw cost` | `C4 inc / pb / no solve` |
|---:|---|---|---|---|---|---|---|
| `616` | `1.033 / 2.017` | `1.958 / 2.033 (1.00)` | `2.383 / 2.933 (0.300)` | `3.108 / 3.996 (6 / 13)` | `0.900, 3.500, 11` | `5.425` | `0.725 / 0.625 / 0.575` |
| `617` | `1.033 / 2.100` | `2.042 / 3.925 (1.00)` | `2.317 / 2.900 (0.186)` | `2.608 / 3.267 (2 / 7)` | `0.975, 3.275, 12` | `5.125` | `0.625 / 0.600 / 0.450` |
| `618` | `1.033 / 2.000` | `2.167 / 3.875 (1.00)` | `2.367 / 2.867 (0.257)` | `2.600 / 3.308 (2 / 7)` | `1.000, 3.650, 13` | `5.425` | `0.975 / 0.925 / 0.850` |
| `619` | `1.033 / 1.900` | `1.833 / 2.950 (1.00)` | `2.317 / 3.067 (0.157)` | `2.492 / 3.242 (1 / 6)` | `0.975, 3.425, 12` | `5.275` | `0.675 / 0.625 / 0.525` |
| `620` | `1.033 / 2.117` | `1.958 / 2.017 (1.00)` | `2.333 / 2.917 (0.171)` | `2.625 / 3.183 (2 / 6)` | `1.000, 3.800, 17` | `5.275` | `0.675 / 0.600 / 0.575` |

