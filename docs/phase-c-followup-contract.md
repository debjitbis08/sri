# Phase C Targeted Follow-Up Contract: Curiosity-to-Learn (`C5`), Bayes-UCB `BOCPD` (`C3`), & Clean `C2` (`seeds 621–625`)

**Status:** Frozen pre-run follow-up contract, 2026-11-30. **No confirmation runs executed on `621–625` at freeze time.**  
**Fresh seeds:** `621, 622, 623, 624, 625` (5 previously unused seeds, strictly disjoint from dev pilot `520`, Phase A `581–595`, Phase B `596–610`, Phase C.1 `611–615`, and Phase C.2 `616–620`). Zero hyperparameter or threshold tuning permitted on `621–625`.  
**Predecessors:** [Phase C.1](phase-c1-contract.md) (`C1 CONFIRMED 3/3`, `C2 REJECTED 1/4`), [Phase C.2](phase-c2-contract.md) (`C3 REJECTED 3/4`, `C4 CONFIRMED 2/2`), and dev pilot validation on `seed = 520` (`D1 = True`, `C5/C3/C2` all PASS on `seed = 520`).  
**Code & unit tests:** [phase_c_core.py](../experiments/phase_c_core.py), [phase_c_followup.py](../experiments/phase_c_followup.py), [test_phase_c_core.py](../tests/test_phase_c_core.py) (`15/15` unit tests passing prior to freeze).

---

## 1. Prior Work & Targeted Upgrades (Calibrated Strictly on Dev `seed = 520`)

Full primary-source citations are recorded in [prior work §Phase C](prior-work.md#phase-c-question-asking-provenance-echo-copying-detection-belnap-b4-revision-and-smooth-change-point-epistemic-control-2026-11-30):

1. **World `C5` (`CuriosityAskToLearn` — Non-Myopic Curiosity to Learn Reusable Rules):**
   - Grounded in adaptive submodularity / non-myopic VoI (Golovin & Krause 2011), interactive task learning / robot question-asking (Laird et al. 2017; Cakmak & Thomaz 2012), and intrinsic learning-progress curiosity (Oudeyer, Kaplan & Hafner 2007).
   - **Why myopic 1-step EVOI fails:** Single-task rewards (`1.8` / `2.4`) are strictly below question cost (`c_ask = 3.0`), so `myopic_evoi_only` refuses to ask (`0` questions) and fails `~99%` of tasks.
   - **Mechanism:** `AmortizedCuriosityController` (`48 B`/relation) prices multi-horizon expected generalization gain $\text{NetVoI}_{\text{curious}}(r) = \Delta U_{\text{now}} + H_{\text{est}}(r) \cdot \hat{g}_{\text{gen}}(r) \cdot \Delta U_{\text{task}} \cdot 0.35 - c_{\text{ask}}$ with recurrence gating (`seen_count >= 2` $\to$ `0` asks on `R_oneoff`) and held-out prequential learning-progress parking (`min_park_probes = 12, preq_trials >= 6, last_preq_acc < 0.12` $\to$ parks `R_random`). User answers train deduplicated 2-step `MitmOE` (for `R_comp`) and a compact `16 KB` (`64×64`) relational operator $M_r$ directly over the frozen `views3` entity geometry `E_lin` (for `R_alg`).
   - **Mandatory real baselines:** `myopic_evoi_only`, `naive_always_curious`, `passive_memorize_user_answers`, and `oracle_curiosity_upper`.
2. **World `C3` Fix (`BoundedBOCPDTracker` Exact Mixture-Variance Bayes-UCB):**
   - Replaces global-step Hoeffding `ucb_c * sqrt(log(total_step) / n_eff)` with exact Law-of-Total-Variance posterior std over the BOCPD run-length mixture + per-domain `domain_step[d]` (`ucb_c = 0.55`). Automatically shrinks UCB once a shifted run settles at `p = 0.15` while keeping `0` cold-start lock-outs on stationary `80%` noise and `1`-strike suspension on high-stakes staleness (full `3.0` `MitmOE` tie-break cost).
3. **World `C2` Clean Follow-Up:**
   - Tests two genuinely symmetric `80%`-seeded peer experts (`peer_X` vs. `peer_Y`) on `peer_dispute_conflict` rounds (eliminating C.1's `95%`-specialist vs. `indep_A` asymmetry), widens the `forged_sybil` weight separation (`5 × 72%` forged Sybils vs. `2 × 85%` independent sources), and evaluates `C2.1` `indep_dawid_skene` ask-rate reduction on the 5-seed mean + `≥ 4/5` per-seed rule (Rule M5).

---

## 2. Pre-Committed Pass/Fail Bars (`fresh seeds 621–625`, Independent Per-World Verdicts)

Requires global determinism bar **`D1`: `bit_exact == True`** (repeating `seed = 621` smoke replay bit-for-bit) and canonical byte-exact SHA-256 readback verification.

### World `C5` (`CuriosityAskToLearn`, fresh seeds `621–625`)

| Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`F-C5.1`** | Compositional rule learning (`R_comp`, reward `1.8 < c_ask = 3.0`) | `curious_amortized_agent` compiles `R_comp` (`5/5`) in `≤ 8` asks (`5/5`) with `unasked_gen_acc ≥ 0.95` (`5/5`), while `myopic_evoi_only` asks `0` (`5/5`) and stays at `acc ≤ 0.05` (mean) |
| **`F-C5.2`** | Frozen-`views3` algebraic rule learning (`R_alg`, reward `2.4 < c_ask = 3.0`) | `curious_amortized_agent` compiles `R_alg` (`5/5`) with `unasked_gen_acc ≥ 0.90` (mean, `5/5 ≥ 0.85`), while `passive_memorize_user_answers` stays at `unasked_gen_acc ≤ 0.05` (mean) |
| **`F-C5.3`** | Curiosity discipline — parking unlearnable `R_random` & ignoring `R_oneoff` | `curious_amortized_agent` parks `R_random` (`5/5`) at `ask_rate ≤ 0.30` (`5/5`, vs. `naive_always_curious ≥ 0.55` `5/5`) and asks **`0`** on `R_oneoff` (`5/5`, vs. `naive_always_curious ≥ 0.90` `5/5`) |
| **`F-C5.4`** | Total net utility & question efficiency dominance | `curious_amortized_agent` beats `myopic_evoi_only` (`mean margin ≥ +150.0`, `5/5`), `passive_memorize_user_answers` (`mean margin ≥ +250.0`, `5/5`), and `naive_always_curious` (`mean margin ≥ +20.0`, `5/5`, using `≤ 65%` as many total questions `5/5`) |

### World `C3` Follow-Up (Exact Mixture-Variance Bayes-UCB `BOCPD`, fresh seeds `621–625`)

| Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`F-C3.3`** | `specialist`, `noisy80`, and tightened `stale_reversible` (`≤ 0.18`) at full `3.0` tie-break cost | `mitmoe_composite_discovered == True` (`5/5`); `specialist ≤ 1.35` (`5/5`, beats `global` by `≥ 0.40` `5/5`); `noisy80` `usage ≥ 0.90` (mean, `5/5 ≥ 0.85`), `cost ≤ 2.40` (beats `cliff` by `≥ 0.50` `5/5`); `stale_reversible` **`post_shift_stale ≤ 0.18`** (mean) and `cost ≤ 2.60` (beats `stationary` by `≥ 0.40` `5/5` and `always_slow_safe` `3.00` `5/5`) |
| **`F-C3.4`** | High-stakes staleness ($p^* = 0.867$) & clean stationary controls | `stale_high_stakes`: `mean_cost ≤ 2.95` (beats `always_slow_safe 3.00`), `hs_failures ≤ 3.5` (mean), beating `phase_b_cusum_ucb` on `cost` (`≥ 0.35`, `5/5`) and strictly fewer failures (`5/5`). Clean control: `0.0%` rev / `≤ 10%` hs spot-checks (`0` fails `5/5`) |

### World `C2` Follow-Up (Symmetric `peer_dispute_conflict` + Sharp Forged-Sybil Ratio, fresh seeds `621–625`)

| Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`F-C2.1`** | Specialist accuracy & low ask rate (mean-based baseline check) | `specialist acc ≥ 0.90` (`5/5 ≥ 0.85`, beats `global` by `≥ +0.10`, `≥ 4/5`), `ask_rate ≤ 0.12` (beats `majority` by `≥ 0.40` `5/5` and `dawid_skene` by `≥ 0.30` mean, `≥ 4/5`) |
| **`F-C2.2`** | Layer-1 explicit-origin echo defense | `explicit_echo acc ≥ 0.88` (mean, beats `majority` by `≥ +0.12`, `≥ 4/5`) |
| **`F-C2.3`** | Layer-2 Dong statistical copying defense against forged-origin Sybils | `p_copy(syb) ≥ 0.85` & `p_copy(indep) ≤ 0.15` (`5/5`); `forged_sybil acc ≥ 0.90` (mean), beating `origin_tag_only_no_stats` (`≥ +0.10`, `≥ 4/5`), `dawid_skene` (`≥ +0.15`, `5/5`), and `majority` (`≥ +0.15`, `5/5`) |
| **`F-C2.4`** | Symmetric Belnap `DISPUTED` & `hen→bird` multi-valued preservation | `peer_dispute_conflict` `disputed_rate ≥ 0.70` (mean, `5/5 ≥ 0.50`); `hen→bird` recall `== 1.0` (`0` false disputes `5/5`, vs. `force_single_valued == 0.0` `5/5`) |

---

## 3. Results (Executed 2026-11-30, Fresh Seeds `621–625`)

- **Verdicts:** **`C2_VERDICT = CONFIRMED` (`4/4` bars PASS)** | **`C5_VERDICT = REJECTED` (`3/4` bars PASS: `F-C5.1, F-C5.3, F-C5.4` PASS `5/5`; `F-C5.2` hit `0.8874` unseen `R_alg` generalization from `12–17` asks vs. `≥ 0.90` bar, `0.0126` shy)** | **`C3_VERDICT = REJECTED` (`1/2` bars PASS: every single `BOCPD` metric passed `5/5` — slashing `stale_reversible` `post_shift_stale` from `0.2143 → 0.0943` with `max 0.114 << 0.18` — while `F-C3.3` tripped solely on `mitmoe_composite_discovered = False` on `seed 621` inside Phase B's 6-probe `ToolDiscoveryProber`)** | **`D1_bit_exact = True`**.
- **Provenance & hashes:**
  - Frozen contract SHA-256 at execution: `7df78a3a7d844b9217d1174d20f24f69ca155db2e034a377b9d0041ce34b93d9`
  - Scientific JSON SHA-256 (verified byte-for-byte on readback): `3c2501607a8f5515ad13dc695d1d921ad4df8b1fa020dba6a1ea2b138a3ab5a4`
  - Artifacts: [phase-c-followup.json.gz](../reports/phase-c-followup.json.gz) and [phase-c-followup-runtime.json](../reports/phase-c-followup-runtime.json).
- **Computation:** **`34.48 s` wall** across `5` parallel single-thread CPU workers (**`96.57 s` aggregate worker CPU**, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`, `torch_num_threads=1`, `peak_cuda_bytes: null`), max worker peak RSS **`347.75 MiB`**.

### 3.1 Pre-Committed Bar Ledger (`621–625`)

| Bar | Verdict | Measured (`5`-seed summary) |
|---|---|---|
| **`D1`** | **PASS** | `bit_exact = True` on repeated `seed = 621` replay |
| **`F-C5.1`** | **PASS** | `R_comp`: compiled on **`5/5`** in exactly **`3` asks** (`0.973` unseen gen acc `5/5`) vs. `myopic_evoi_only = 0` asks (`0.008` acc) |
| **`F-C5.2`** | **FAIL** | `R_alg` (`16 KB` operator on frozen `views3` `E_lin`): **`0.8874` unseen gen acc** (`0.816–0.979`, vs. `passive_memorize = 0.000` `5/5`) from only `12–17` asks (`4/5` compiled); missed `≥ 0.90` mean by `0.0126` (`s621` stopped at `12` asks with `0.816` when margin crossed `2.2`) |
| **`F-C5.3`** | **PASS** | Curiosity discipline: `R_random` parked on **`5/5`** at `12/40 = 0.30` asks (vs. `naive_always_curious = 0.70–0.85`), **`0/20` asks on `R_oneoff` (`5/5`)** (vs. `naive = 1.00`) |
| **`F-C5.4`** | **PASS** | **`curious_amortized_agent = +241.08`** net utility (`29.6` avg asks) crushes `myopic_evoi_only = +2.52` (`+238.56`, `5/5`), `passive_memorize = -159.0` (`+400.08`, `5/5`), and `naive_always_curious = +208.56` (`+32.52`, `5/5`, **`57%` fewer asks: `29.6` vs. `69.4`**) |
| **`F-C3.3`** | **FAIL** | **Every `BOCPD` metric passed `5/5`:** `specialist = 1.033` vs. `global = 1.983`, `noisy80 = 99.67%` usage (`2.002` cost vs. `cliff = 3.290`, `-1.289` `5/5`), **`stale_reversible` `post_shift_stale = 0.0943` (`max 0.114 << 0.18` — `2.3×` sharper than C.2's `0.2143`!)**, cost `2.257` vs. `stationary = 3.034` (`5/5`). Missed solely on `mitmoe_composite_discovered = False` on `s621` (`4/5`) inside `ToolDiscoveryProber(extra_unary_probes_per_tool=6)` |
| **`F-C3.4`** | **PASS** | `stale_high_stakes` (full `3.0` tie-break cost): **`2.6783` cost (`2.6` fails)** beats `always_slow_safe` (`3.000`) and crushes Phase B `CUSUM-UCB` (`3.4150`, `8.0` fails — **`5/5` on BOTH cost and failures!**); clean control `0.0%` rev / `7.5–8.3%` hs (`0` fails `5/5`) |
| **`F-C2.1`** | **PASS** | `specialist = 0.9500` (`min 0.938`), **`0.00` ask rate (`5/5`!)** vs. `global = 0.706` and `majority / DS` |
| **`F-C2.2`** | **PASS** | `explicit_echo = 0.9814` (`5/5`) vs. `majority = 0.688` (`5/5`) |
| **`F-C2.3`** | **PASS** | **`p_copy(syb) = 1.000 vs. indep = 0.000` (`5/5`)**, **`forged_sybil = 0.9813`** vs. `origin_tag_only = 0.8750` (`+0.1063`, `5/5`!) and `majority/DS` (`5/5`) |
| **`F-C2.4`** | **PASS** | **`peer_dispute_conflict = 0.7846` (`min 0.692`, `5/5`!)**, **`hen→bird` recall `= 1.000` (`0` false disputes, `5/5`)** vs. `force_single_valued = 0.000` (`5/5`) |

### 3.2 Per-Seed Breakdown (`621–625`)

| Seed | `C5 cur / myo / nai / mem` | `C5 alg (asks, gen)` | `C5 asks (cur / nai)` | `C3 n80 (b/cl, u)` | `C3 rev (b/st, pst)` | `C3 hs (b/cu, f)` | `C2 syb (f/o)` | `C2 peer_disp` |
|---:|---|---|---|---|---|---|---|---|
| `621` | `231.6 / 4.2 / 212.4 / -159` | `12a, 0.816` | `27 / 69` | `2.167 / 3.017 (1.00)` | `2.267 / 3.067 (0.086)` | `2.517 / 3.125 (2/7)` | `1.000 / 0.812` | `0.692` |
| `622` | `254.4 / 2.4 / 225.0 / -159` | `14a, 0.938` | `29 / 62` | `1.758 / 4.017 (0.98)` | `2.250 / 3.067 (0.100)` | `2.608 / 3.200 (2/6)` | `0.969 / 0.906` | `0.692` |
| `623` | `228.0 / 2.4 / 184.2 / -159` | `14a, 0.823` | `29 / 76` | `1.917 / 2.550 (1.00)` | `2.233 / 2.950 (0.114)` | `2.508 / 3.283 (1/7)` | `0.969 / 0.938` | `0.769` |
| `624` | `233.4 / 0.0 / 205.8 / -159` | `17a, 0.882` | `32 / 68` | `2.125 / 3.900 (1.00)` | `2.267 / 3.067 (0.086)` | `2.625 / 3.217 (2/6)` | `1.000 / 0.875` | `0.923` |
| `625` | `258.0 / 3.6 / 215.4 / -159` | `16a, 0.979` | `31 / 72` | `2.042 / 2.967 (1.00)` | `2.267 / 3.017 (0.086)` | `3.133 / 4.250 (6/14)` | `0.969 / 0.844` | `0.846` |

