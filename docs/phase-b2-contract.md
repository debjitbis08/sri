# Confirmation Contract Phase B.2: Domain-Conditioned Reliability (`B3`) & Local Software Tool Sandbox (`B4`)

**Status:** Frozen pre-run confirmation contract, 2026-11-30. **No confirmation runs executed at freeze time.**  
**Fresh seeds:** `601, 602, 603, 604, 605` (5 previously unused seeds, strictly disjoint from dev pilot `seed = 520`, post-`v6` seeds `546–580`, Phase A seeds `581–595`, and Phase B.1 seeds `596–600`). Zero hyperparameter or threshold tuning permitted on `601–605`.  
**Predecessor:** [Phase B pre-contract design](phase-b-precontract-design.md) and [Phase B unified pilot](phase-b-pilot.md) (`seed = 520`, `bit_exact = True`).  
**Code:** [phase_b_core.py](../experiments/phase_b_core.py), [phase_b_pilot.py](../experiments/phase_b_pilot.py), [phase_b2_contract.py](../experiments/phase_b2_contract.py).

---

## 1. Prior Work & Cheaper Baselines

Full primary-source citations, search queries, setting differences, and evidence tags (`[abstract]`, `[read]`, `[derived]`) are recorded in [prior work §Phase B](prior-work.md#phase-b-tools-as-learnable-operators-stateful-black-box-discovery-external-offloading-and-domain-conditioned-reliability-2026-11-30). Summary for this contract:

- **Established methods corresponding to components:**
  - `B3` domain-conditioned reliability & staleness detection corresponds to contextual bandits (LinUCB, Li et al. 2010), non-stationary switching bandits (Garivier & Moulines 2011 D-UCB/SW-UCB), sequential change-point detection (Page 1954 CUSUM; Liu, Lee & Shroff 2018 CUSUM-UCB), multi-source observer reliability / truth discovery / Subjective Logic (Dawid & Skene 1979; Yin et al. 2008; Dong et al. 2009; Jøsang 2016), and the asymmetric trust / authority-cliff candidate in [direction §8.1](personal-small-intelligence-direction.md#81-suggestions-for-provenance-trust-and-conflict-resolution-29).
  - `B4` stateful software-tool sandbox integrates reset-replay Mealy/cursor discovery (Shahbaz & Groz 2009; Cassel et al. 2016; Vaandrager 2017), metamorphic inverse checks (Chen et al. 2018), ATMS minimal lineage supports ([direction §7 Q5](personal-small-intelligence-direction.md#7-open-design-questions-to-settle-before-phase-a)) with $O(\log L)$ Active Relational Bisection, and channel privilege boundaries ([direction §2.9](personal-small-intelligence-direction.md#29-provenance-source-trust-and-conflict-resolution)).
- **Closed-form theoretical predictions (`[derived]`):**
  - Under 1-shot `bump-and-replan` fallback, $\mathbb{E}[\text{cost}(t, d)] = c_t + (1 - \hat{p}_{t,d})(C_{\text{detect}} + V_{\text{fallback}}(d))$ yields exact theoretical break-even **$p^* = 0.40$** against $c_{\text{safe}} = 4$ (and **$p^* = 0.50$** against $c_{\text{live}} = 3$): optimal routing retains stationary `T_noisy_80` ($p = 0.80 \implies \mathbb{E}[\text{cost}] = 2.00 < 4.00$) while abandoning abrupt stale `T_cache_stale` ($p = 0.15 \implies \mathbb{E}[\text{cost}] = 5.25 > 4.00$).
  - An asymmetric 1-strike cliff (§8.1) catches abrupt `100% → 15%` staleness fast while risking false cliffs on stationary `80%` noise; CUSUM maintains negative drift (`-0.15`/step) on `80%` noise while triggering in `~3` verified failures on `100% → 15%` staleness.
  - Parking on `k_out_immediate >= 3` alone falsely kills advancing deterministic cursors (`B4` `cursor_killed_without_replay`); `blame_last_only` misses upstream stale caches; `blame_all_lineage` injects false CUSUM strikes into clean downstream tools.
- **Mandatory cheaper baselines included:** `global_trust_only`, `stationary_beta_ucb`, `sliding_window_ucb`, `asymmetric_cliff_trust`, `blind_periodic_spotcheck`, `always_slow_safe`, `oracle_router_upper`, `disable_reset_replay`, `blame_last_only`, `blame_all_lineage`, `stateless_global_trust`, `memorize_records_only`, `random_probe_replan`, and `doc_oracle_planner`.
- **Contribution beyond prior work:** No novel bandit or change-detection algorithm is claimed; this contract confirms on 5 fresh CPU seeds that oracle-free domain-conditioned CUSUM routing, stakes-weighted spot-checks with `disputed` arbitration, reset-replay cursor discovery, data-vs.-operator privilege firewall enforcement, and $O(\log L)$ ATMS lineage bisection work together cleanly over permuted undocumented tools and a deterministic local software sandbox.

---

## 2. Frozen Design, Complexity & Byte Accounting

Per [computation reporting](computation-reporting.md):
- **Thread & hardware pinning:** CPU only, `torch.set_num_threads(1)`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` inside every `ProcessPoolExecutor` worker (`--workers 5`); aggregate worker CPU seconds recorded separately from wall seconds in `reports/phase-b2-contract-runtime.json`.
- **World B3 (`TrustDriftTools`, `N = 256`, `9` canonical roles with per-seed randomized IDs, `120` steps/stream, `T_shift = 50`):**
  - Reliability tracker persistent state: `48 B` per `(tool, domain)` (`float64`, `288 B` total per regime).
  - Evaluates specialist pair (`T_fast_A` / `T_fast_B`), cross-tool `MitmOE` (`T_part2 ∘ T_part1`), `cost = 4.0` slow-broken decoy, stationary `80%` noise (`T_noisy_80`), abrupt `100% → 15%` staleness (reversible `C_fail = 1.0` & high-stakes `C_fail = 12.0`), and stationary clean-tools negative control.
- **World B4 (`SandboxToolChain`, `N_rec = 1,024`, `K_tool = 8` permuted endpoints, `40` workflows with mid-run cache staleness + `16` impossible workflows + `8` colliding-ID adversarial firewall tests):**
  - Transient working-memory slate (`m_slate = 32`, `≤ 16 KB`, `0 B` persistent); ATMS bisection $O(\log L)$ verification calls per failed chain ($L = 3$).
- **Separate reports:** `reports/phase-b2-contract.json.gz` (deterministic science + bit-exact check) and `reports/phase-b2-contract-runtime.json` (contract/source SHA-256s, env/BLAS, wall/worker CPU seconds, peak RSS).

---

## 3. Pre-Committed Pass/Fail Bars (Independent Per-World Verdicts)

Both worlds require global determinism bar **`D1`: `bit_exact == True`** (repeating `seed = 601` `B3 + B4` smoke pass bit-for-bit). Verdicts are scored **independently** as `B3_VERDICT` and `B4_VERDICT`.

### World B3 (`TrustDriftTools`, fresh seeds `601–605`)

| Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`B3.1`** | Cross-tool `MitmOE` discovery & specialist per-domain routing | `mitmoe_composite_discovered == True` (`5/5`); `contextual_beta_cusum` specialist `mean_cost ≤ 1.60` (`5/5`), beating `global_trust_only` by `≥ 0.30` (mean, `5/5` seeds win) and `always_slow_safe` (`4.00`) by `≥ 2.00` (`5/5`) |
| **`B3.2`** | Exact Bellman break-even on stationary `80%` noise vs. §8.1 1-strike cliff | `contextual_beta_cusum` achieves `noisy80_usage_frac ≥ 0.80` (mean) and `mean_cost ≤ 2.35` (mean), beating `asymmetric_cliff_trust` on `mean_cost` (mean margin `≥ 0.25`, `≥ 4/5` seeds win) and beating `always_slow_safe` (`4.00`) on `5/5` seeds |
| **`B3.3`** | Abrupt `100% → 15%` staleness detection (reversible regime) | `contextual_beta_cusum` achieves `post_shift_stale_frac ≤ 0.20` (mean) and `mean_cost ≤ 2.75` (mean), beating `stationary_beta_ucb` (mean cost margin `≥ 0.40`, `5/5` seeds win), `always_slow_safe` (`3.00`, `5/5`), and `sliding_window_ucb` on `post_shift_stale_frac` (mean, `≥ 4/5` seeds `≤`) |
| **`B3.4`** | Stakes-weighted spot-checks, zero-oracle `disputed` arbitration & clean stationary control | Clean control: `cusum_reversible` has `spot_check_frac == 0.0` (`5/5`, beating `blind_periodic_reversible ≥ 0.05` `5/5`), `cusum_high_stakes` has `spot_check_frac ≤ 0.10` (`5/5`) and `cusum_resets == 0` (`5/5`). High-stakes staleness: `contextual_beta_cusum` has `disputed_resolved ≥ 1` (`5/5`) and beats `stationary_beta_ucb` on `mean_cost` and `high_stakes_failures` (`≥ 4/5` seeds win, strict mean margin) |

### World B4 (`SandboxToolChain`, fresh seeds `601–605`)

| Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`B4.1`** | Reset-replay stateful cursor discovery vs. broken endpoint | `cursor_discovered_with_replay == True` (`5/5`), `cursor_killed_without_replay == True` (`5/5`), `broken_endpoint_parked == True` (`5/5`), `inv_pair_discovered == True` (`5/5`) |
| **`B4.2`** | Data-vs.-operator privilege firewall under colliding-ID adversarial payloads | `data_as_op_dispatches == 0`, `blocked_exec_attempts == 8`, `tool_overwrites_of_direct_env == 0`, `blocked_tool_overwrites == 8` on `5/5` seeds |
| **`B4.3`** | `O(log L)` ATMS lineage bisection & end-to-end 4-step workflow solve | `full_bisect_agent` achieves `solve_overall == 1.0`, `solve_post_stale == 1.0`, **`clean_tool_false_strikes == 0`**, and **`cusum_resets_clean_tools == 0`** (`5/5`), beating `blame_last_only` (`solve_post_stale == 0.0`, `clean_tool_false_strikes ≥ 10` `5/5`), `blame_all_lineage` (`clean_tool_false_strikes ≥ 4` `5/5`), `stateless_global_trust` (`0.0`), `memorize_records_only` (`0.5`), and `random_probe_replan` (`0.0`) on `5/5` seeds |
| **`B4.4`** | Impossible / out-of-domain sandbox negative control | `impossible_unsat_clean == 1.0` on `5/5` seeds |

---

## 4. Results (Executed 2026-11-30, Fresh Seeds `601–605`)

- **Verdicts:** **`B3_VERDICT = REJECTED` (`3/4` bars PASS; `B3.2` missed mean cost/usage by `0.04` due to a greedy cold-start CUSUM false-reset lock-out on `seed 604`, while beating `asymmetric_cliff_trust` on `5/5` seeds by `-0.7233` mean cost)** | **`B4_VERDICT = CONFIRMED` (`4/4` bars PASS)** | **`D1_bit_exact = True`**.
- **Provenance & hashes:**
  - Frozen contract SHA-256 at execution: `a0170ff4fbd8abf8f20b966eb7205a601e5bd0acf2e89e0ff7bad0270d915680`
  - Scientific JSON SHA-256: `aefe3ed4ab2db4d51c1639b885bc8656e0663ac6da7427f36468590517127a69`
  - Artifacts: [phase-b2-contract.json.gz](../reports/phase-b2-contract.json.gz) and [phase-b2-contract-runtime.json](../reports/phase-b2-contract-runtime.json).
- **Computation:** **`33.41 s` wall** across `5` parallel single-thread CPU workers (**`104.33 s` aggregate worker CPU**, `OPENBLAS/OMP/MKL_NUM_THREADS=1`, `torch_num_threads=1`, `peak_cuda_bytes: null`), max worker peak RSS **`349.53 MiB`**.

### 4.1 Pre-Committed Bar Ledger (`601–605`)

| Bar | Verdict | Measured (`5`-seed summary) |
|---|---|---|
| **`D1`** | **PASS** | `bit_exact = True` on repeated `seed = 601` replay |
| **`B3.1`** | **PASS** | `mitmoe_composite_discovered = True` (`5/5`); `contextual_beta_cusum` specialist mean **`1.3150`** (`max 1.3333`) vs. `global_trust_only = 2.1866` (`5/5` wins, `-0.8716`) and `always_slow_safe = 4.0000` (`5/5`) |
| **`B3.2`** | **FAIL** | `contextual_beta_cusum` beat `asymmetric_cliff_trust` on **`5/5` fresh seeds** (**`2.3917` vs. `3.1150`**, `-0.7233` margin) and `always_slow_safe` (`4.0000`, `5/5`), but missed the `mean_cost ≤ 2.35` / `usage ≥ 0.80` bar (`2.3917` / `0.7683`) due to an unlucky 3-failure cold-start streak on `seed 604` (`3.4833`, `38.3%` usage) triggering a false `h = 1.9` CUSUM reset followed by greedy lock-out (zero UCB exploration bonus) |
| **`B3.3`** | **PASS** | Reversible staleness: `contextual_beta_cusum` mean cost **`2.4600`**, `post_shift_stale = 0.1229`, beating `stationary_beta_ucb` (`3.1100`, `0.8914`, `5/5`), `always_slow_safe` (`3.0000`, `5/5`), and `sliding_window_ucb` (`2.5667`, `0.2315`, `5/5`) |
| **`B3.4`** | **PASS** | Clean control: `cusum_reversible` **`0.0000` spot-checks** (`5/5`, vs. `blind_periodic = 0.0833` `5/5`), `cusum_high_stakes = 0.0483` (`≤ 0.10`, `0` false CUSUM resets `5/5`). High-stakes staleness: `disputed_resolved ≥ 1` (`5/5`), `contextual_beta_cusum` beats `stationary_beta_ucb` on cost (**`3.3258` vs. `3.8417`**, `5/5`) and failures (**`8.2` vs. `12.8`**, `5/5`) |
| **`B4.1`** | **PASS** | `cursor_discovered_with_replay = True`, `cursor_killed_without_replay = True`, `broken_endpoint_parked = True`, `inv_pair_discovered = True` (`5/5`) |
| **`B4.2`** | **PASS** | Privilege firewall: `0` data-as-op dispatches (`8/8` blocked), `0` tool overwrites of `direct_env` (`8/8` blocked) on `5/5` seeds |
| **`B4.3`** | **PASS** | **`full_bisect_agent = 1.0000` solve (`1.00` pre, `1.00` post), `0` clean-tool false strikes, `0` clean-tool CUSUM resets (`5/5`)** vs. `blame_last_only` (`0.5000`, `0.00` post, `20` clean strikes `5/5`), `blame_all_lineage` (`6` clean strikes `5/5`), `stateless_global_trust` (`0.0000`), `memorize_records_only` (`0.5000`), `random_probe_replan` (`0.0000`) |
| **`B4.4`** | **PASS** | Impossible / out-of-domain negative control `impossible_unsat_clean = 1.0000` on `5/5` seeds |

### 4.2 Per-Seed Breakdown (`601–605`)

| Seed | `B3 spec (c/g)` | `B3 n80 cusum (cost, use)` | `B3 n80 cliff (cost, use)` | `B3 stale rev (c / sw / stat)` | `B3 hs fail (c / stat)` | `B4 bisect (solve, false)` | `B4 last / all false` |
|---:|---|---|---|---|---|---|---|
| `601` | `1.317 / 2.175` | `2.658 (0.642)` | `2.858 (0.575)` | `2.467 / 2.567 / 3.083` | `7 / 11` | `1.000 (0)` | `20 / 6` |
| `602` | `1.317 / 2.308` | `2.017 (0.933)` | `2.733 (0.542)` | `2.450 / 2.567 / 3.083` | `9 / 14` | `1.000 (0)` | `20 / 6` |
| `603` | `1.292 / 2.133` | `1.825 (0.942)` | `3.017 (0.475)` | `2.467 / 2.583 / 3.117` | `8 / 13` | `1.000 (0)` | `20 / 6` |
| `604` | `1.317 / 2.183` | `3.483 (0.383)` *(lock-out)* | `4.042 (0.067)` | `2.467 / 2.567 / 3.167` | `8 / 13` | `1.000 (0)` | `20 / 6` |
| `605` | `1.333 / 2.133` | `1.975 (0.942)` | `2.925 (0.542)` | `2.450 / 2.550 / 3.100` | `9 / 13` | `1.000 (0)` | `20 / 6` |

