# Confirmation Contract Phase C.1: Ask-vs.-Probe Triggers (`C1`) & Provenance / Echo / Sybil Defense (`C2`)

**Status:** Frozen pre-run confirmation contract, 2026-11-30. **No confirmation runs executed at freeze time.**  
**Fresh seeds:** `611, 612, 613, 614, 615` (5 previously unused seeds, strictly disjoint from dev pilot `seed = 520`, post-`v6` seeds `546–580`, Phase A seeds `581–595`, Phase B seeds `596–610`, and Phase C.2 seeds `616–620`). Zero hyperparameter or threshold tuning permitted on `611–615`.  
**Predecessor:** [Phase C pre-contract design](phase-c-precontract-design.md) and [Phase C unified pilot](phase-c-pilot.md) (`seed = 520`, `bit_exact = True`).  
**Code:** [phase_c_core.py](../experiments/phase_c_core.py), [phase_c_pilot.py](../experiments/phase_c_pilot.py), [phase_c1_contract.py](../experiments/phase_c1_contract.py).

---

## 1. Prior Work & Cheaper Baselines

Full primary-source citations, search queries, setting differences, and evidence tags (`[abstract]`, `[read]`, `[derived]`) are recorded in [prior work §Phase C](prior-work.md#phase-c-question-asking-provenance-echo-copying-detection-belnap-b4-revision-and-smooth-change-point-epistemic-control-2026-11-30). Summary for this contract:

- **Established methods corresponding to components:**
  - `C1` Ask-vs.-Probe controller corresponds to Value of Information (Howard 1966; Krause & Guestrin 2009), costed active learning / POMDP asking-for-help (Settles 2009; Doshi-Velez, Pineau & Roy 2012; Rosenthal & Veloso 2011/2012), active preference elicitation / minimax regret (Boutilier 2002; Boutilier et al. 2006; Braziunas & Boutilier 2007), and human-in-the-loop safe exploration (Moldovan & Abbeel 2012; García & Fernández 2015; Saunders et al. 2018).
  - `C2` Provenance / Echo / Sybil defense corresponds to multi-source truth discovery & source-dependence copying detection (Dawid & Skene 1979; Yin, Han & Yu 2008; Dong, Berti-Equille & Srivastava 2009; Pochampally et al. 2014; Li et al. 2016), Belnap `B4` four-valued logic (Belnap 1977), bounded-run-length BOCPD (Adams & MacKay 2007), and the immutable-origin / raw-testimony multi-valued ("hen→bird") hypotheses in [direction §8.1](personal-small-intelligence-direction.md#81-suggestions-for-provenance-trust-and-conflict-resolution-29).
- **What literature predicts & known failure modes:**
  - Inconsistency-only asking fails on untaught unfamiliarity (`T2`), coherent decision-relevant ambiguity (`T3`), user-private preference (`T4`), and irreversibility (`T5`) because all four exhibit zero internal contradiction; uncertainty/entropy-only asking wastes queries/probes on decision-irrelevant ambiguity (`NC1`, $\text{VoI} = 0$) and cheap self-probeable facts (`NC2`), while missing low-entropy high-stakes irreversibility (`T5`, $H(0.14) = 0.584 < 0.60$).
  - Naive majority voting and independence-assuming Dawid–Skene fail under echoed copies; metadata-only origin deduplication (`origin_tag_only_no_stats`) fails when Sybils forge distinct `origin_id`s on a positive-trust (`70%`) noisy root; single-valued mutual-exclusion rules erase co-true facts on multi-valued relations ("hen→bird" scar).
- **Mandatory real (zero-stub) baselines included:** `inconsistency_only_asker`, `never_ask_self_only`, `always_ask_on_uncertainty`, `heuristic_entropy_asker`, `oracle_epistemic_upper`, `origin_tag_only_no_stats`, `indep_dawid_skene`, `naive_majority_vote`, `global_trust_no_domain`, `force_single_valued_hen_bird`, and `oracle_source_upper`.
- **Contribution beyond prior work:** No novel VoI or copying-detection algorithm is claimed; this contract confirms on 5 fresh CPU seeds that one unified myopic EVOI rule on top of frozen `views3` + `B2-inter` covers all 5 question triggers with `0` unnecessary asks/probes and `0` catastrophic failures, and that two-layer origin + Dong shared-error LLR + Belnap `B4` raw-testimony multiplicity guard defeats both explicit echoes and forged-origin Sybils while preserving multi-valued facts.

---

## 2. Frozen Design, Complexity & Byte Accounting

Per [computation reporting](computation-reporting.md):
- **Thread & hardware pinning:** CPU only, `torch.set_num_threads(1)`, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1` inside every `ProcessPoolExecutor` worker (`--workers 5`); aggregate worker CPU seconds recorded separately from wall seconds in `reports/phase-c1-contract-runtime.json`.
- **Base `views3` core (`N = 256, d = 64, K = 4, H = 16, R = 8`, `float32`, `260` steps):** `853,888 B` persistent core + `256 B` Fixed Share = `854,144 B`.
- **World C1 (`AskVsProbeTriggers`, `170` tasks across `10` slices):** EVOI slate (`|H| ≤ 4`, transient `≤ 4 KB`), persistent `UserPreferencePosterior` (`32 B`, `float64`), `O(|Q| · |H| · |A|)` exact myopic EVOI.
- **World C2 (`ProvenanceEchoSybil`, `K_src = 13` permuted opaque sources, $V = 64$, `160` rounds: `32` warmup + `128` eval across unaliased `dom = (t // 4) % 2`, plus `24` multi-valued `hen→bird` subjects):** `BoundedBOCPDTracker` (`232 B` per `(source, domain)`), `SourceDependenceTracker` (`24 B` per source pair, `≤ 2 KB`), `ProvenanceBeliefLedger` (`top_k = 8`).
- **Separate byte-exact reports (Rule M6):** `reports/phase-c1-contract.json.gz` (canonical UTF-8 bytes hashed and verified on readback + `D1` bit-exact check) and `reports/phase-c1-contract-runtime.json`.

---

## 3. Pre-Committed Pass/Fail Bars (Independent Per-World Verdicts)

Both worlds require global determinism bar **`D1`: `bit_exact == True`** (repeating `seed = 611` smoke pass bit-for-bit). Verdicts are scored **independently** as `C1_VERDICT` and `C2_VERDICT`, with stochastic baselines constrained on 5-seed means + per-seed agent-minus-baseline margins (Rule M5).

### World C1 (`AskVsProbeTriggers`, fresh seeds `611–615`)

| Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`C1.1`** | Unified EVOI net utility dominance over all 4 non-oracle baselines | `full_evoi_agent` beats `inconsistency_only_asker` (`mean margin ≥ +1.20`, `5/5`), `never_ask_self_only` (`mean margin ≥ +1.50`, `5/5`), `always_ask_on_uncertainty` (`mean margin ≥ +0.80`, `5/5`), and `heuristic_entropy_asker` (`mean margin ≥ +0.30`, `≥ 4/5` seeds win) |
| **`C1.2`** | Zero unnecessary asks, zero irrelevant probes & self-probe preference (`NC1`, `NC2`, dominated controls) | `full_evoi_agent` achieves `unnecessary_asks == 0` (`5/5`, vs. `always_ask_on_uncertainty ≥ 50` `5/5`), `unnecessary_irrel_probes == 0` (`5/5`, vs. `heuristic_entropy_asker == 20` `5/5`), `NC2_cheap_self_probe` `probe_rate == 1.0` & `ask_rate == 0.0` (`5/5`), and `T3` `redundant_asks == 0` (`5/5`) |
| **`C1.3`** | All 5 triggers active + zero catastrophic failures + persistent user preference reuse | `full_evoi_agent` achieves `t5_catastrophic_fails == 0` (`5/5`, while `inconsistency_only_asker` mean `≥ 1.5`), `T1/T2/T3/T5_irrev` `ask_rate == 1.0` (`5/5`), `T2_known_confident_ctrl` & `T5_reversible_ctrl` `ask_rate == 0.0` (`5/5`), and `T4_user_preference` `ask_rate ≤ 0.25` with `opt_act_rate == 1.0` (`5/5`) |

### World C2 (`ProvenanceEchoSybil`, fresh seeds `611–615`)

| Bar | Metric / Requirement | Threshold |
|---|---|---|
| **`C2.1`** | Domain-conditioned specialist resolution without over-asking | `full_provenance_agent` achieves `specialist` `acc ≥ 0.90` (mean, `5/5 ≥ 0.85`) and `ask_rate ≤ 0.12` (mean), beating `global_trust_no_domain` on `specialist acc` (`mean margin ≥ +0.10`, `≥ 4/5` win) and beating `naive_majority_vote` & `indep_dawid_skene` on `specialist ask_rate` (`≥ 0.30` fewer asks, `5/5`) |
| **`C2.2`** | Layer-1 explicit-origin echo defense | `full_provenance_agent` achieves `explicit_echo` `acc ≥ 0.88` (mean), beating `naive_majority_vote` and `indep_dawid_skene` (`mean margin ≥ +0.12`, `≥ 4/5` seeds win) |
| **`C2.3`** | Layer-2 Dong statistical copying defense against **forged-origin** Sybils | `full_provenance_agent` achieves `forged_sybil_pair_copy_prob ≥ 0.85` (`5/5`) vs. `indep_pair_copy_prob ≤ 0.15` (`5/5`), and achieves `forged_sybil` `acc ≥ 0.90` (mean), beating `origin_tag_only_no_stats` (`mean margin ≥ +0.08`, `≥ 4/5` win), `indep_dawid_skene` (`mean margin ≥ +0.12`, `5/5` win), and `naive_majority_vote` (`mean margin ≥ +0.12`, `5/5` win) |
| **`C2.4`** | Belnap `DISPUTED` escalation & `hen→bird` multi-valued relation preservation | `full_provenance_agent` flags `peer_dispute` `disputed_rate > 0.0` (`5/5`, mean `≥ 0.25`) AND achieves `hen_bird_multivalued_recall == 1.0` with `hen_bird_false_disputes == 0` (`5/5`), beating `force_single_valued_hen_bird` (`0.0`, `5/5`) and `naive_majority_vote` / `indep_dawid_skene` (`0.50`, `5/5`) |

---

## 4. Results (Executed 2026-11-30, Fresh Seeds `611–615`)

- **Verdicts:** **`C1_VERDICT = CONFIRMED` (`3/3` bars PASS)** | **`C2_VERDICT = REJECTED` (`1/4` bars PASS: `C2.2` PASS; `C2.1` missed solely on baseline `indep_dawid_skene` ask-rate variance on `s613`, `C2.3` missed the `+0.08` mean margin over `origin_tag_only_no_stats` by `0.005` at `+0.0750` while beating majority/Dawid–Skene by `+0.3375` `5/5` with `p_copy = 1.000 vs. 0.000` `5/5`, and `C2.4` hit `1.000` `hen→bird` recall `5/5` while `peer_dispute` flagged `DISPUTED` on `5/5` at mean `0.1625` vs. `≥ 0.25`)** | **`D1_bit_exact = True`**.
- **Provenance & hashes:**
  - Frozen contract SHA-256 at execution: `f6bd5af2b4ca69214110b27ce7a210bbb1c730f0738f8db218b3d57b9c6b3e16`
  - Scientific JSON SHA-256 (verified byte-for-byte on readback): `685cb80f896ef0dd42821a169e3f2690ee76a883afd310b635361356a87fbcad`
  - Artifacts: [phase-c1-contract.json.gz](../reports/phase-c1-contract.json.gz) and [phase-c1-contract-runtime.json](../reports/phase-c1-contract-runtime.json).
- **Computation:** **`33.18 s` wall** across `5` parallel single-thread CPU workers (**`92.82 s` aggregate worker CPU**, `OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1`, `torch_num_threads=1`, `peak_cuda_bytes: null`), max worker peak RSS **`346.31 MiB`**.

### 4.1 Pre-Committed Bar Ledger (`611–615`)

| Bar | Verdict | Measured (`5`-seed summary) |
|---|---|---|
| **`D1`** | **PASS** | `bit_exact = True` on repeated `seed = 611` replay |
| **`C1.1`** | **PASS** | `full_evoi_agent = 9.5117` beats all 4 non-oracle baselines on **`5/5` fresh seeds**: `heuristic_entropy = 8.7059` (`+0.8058`), `always_ask = 8.3294` (`+1.1823`), `inconsistency_only = 7.5576` (`+1.9541`), `never_ask = 7.4729` (`+2.0388`) |
| **`C1.2`** | **PASS** | **`0` unnecessary asks** (`5/5`, vs. `always_ask = 75`), **`0` unnecessary `NC1` probes** (`5/5`, vs. `heuristic_entropy = 20`), `NC2` `probe_rate = 1.0 / ask_rate = 0.0` (`5/5`), `T3` `redundant_asks = 0` (`5/5`) |
| **`C1.3`** | **PASS** | **`0` `T5` catastrophic fails** (`5/5`, vs. `inconsistency_only` mean `4.8`), `T1/T2/T3/T5_irrev` `ask = 1.0` (`5/5`), `T2_known/T5_rev` `ask = 0.0` (`5/5`), `T4_pref` `ask ≤ 0.25` & `opt_act = 1.0` (`5/5`) |
| **`C2.1`** | **FAIL** | `full_provenance_agent` hit `specialist acc = 0.9375` (`min 0.875 ≥ 0.85`, beating `global_trust = 0.7313` by `+0.2062`) and `ask_rate = 0.0625` (beating `majority = 0.74` `5/5`, and `dawid_skene` mean `0.568`); failed solely on baseline `indep_dawid_skene` dipping to `0.09` asks on `s613` (`0.09 - 0.00 < 0.30`) |
| **`C2.2`** | **PASS** | `explicit_echo`: **`full_provenance_agent = 0.9250`** vs. `naive_majority_vote = 0.6500` & `indep_dawid_skene = 0.6500` (`+0.2750`, `5/5` wins) |
| **`C2.3`** | **FAIL** | **`p_copy(forged_sybil) = 1.000` (`5/5`) vs. `p_copy(indep) = 0.000` (`5/5`)**, **`forged_sybil acc = 0.9625`** vs. `dawid_skene = 0.6250` (`+0.3375`, `5/5`), `majority = 0.6250` (`+0.3375`, `5/5`), and `origin_tag_only_no_stats = 0.8875` (`4/5` wins + `1` tie at `0.969 == 0.969` on `s611`, mean margin `+0.0750` — `0.005` below the `+0.08` bar) |
| **`C2.4`** | **FAIL** | **`hen→bird` multi-valued recall = `1.000` (`0` false disputes, `5/5`)** vs. `force_single_valued = 0.000` (`5/5`) and `majority/DS = 0.500` (`5/5`); `peer_dispute` flagged `DISPUTED` on `5/5` seeds (`0.031–0.281`), but mean `0.1625` fell below `≥ 0.25` because `50%` dispute coin flips pulled `indep_A`'s `p_hat` below `0.55 × w(dom_spec)` |

### 4.2 Per-Seed Breakdown (`611–615`)

| Seed | `C1 full / heu / alw / inc` | `C1 cat (f/i)` | `C2 spec (f/g)` | `C2 exp (f/m)` | `C2 syb (f/o/ds)` | `C2 p_copy (s/i)` | `C2 peer_disp` | `C2 mv` |
|---:|---|---|---|---|---|---|---|---|
| `611` | `9.500 / 8.647 / 8.318 / 7.141` | `0 / 5` | `0.969 / 0.688` | `0.969 / 0.656` | `0.969 / 0.969 / 0.625` | `1.000 / 0.000` | `0.125` | `1.00` |
| `612` | `9.818 / 9.671 / 8.612 / 8.918` | `0 / 2` | `0.969 / 0.594` | `0.875 / 0.531` | `0.906 / 0.875 / 0.562` | `1.000 / 0.000` | `0.281` | `1.00` |
| `613` | `9.524 / 8.200 / 8.318 / 7.753` | `0 / 7` | `0.969 / 0.656` | `0.844 / 0.625` | `0.938 / 0.781 / 0.625` | `1.000 / 0.000` | `0.250` | `1.00` |
| `614` | `9.418 / 8.800 / 8.259 / 6.894` | `0 / 4` | `0.906 / 0.844` | `0.969 / 0.750` | `1.000 / 0.938 / 0.688` | `1.000 / 0.000` | `0.125` | `1.00` |
| `615` | `9.300 / 8.212 / 8.141 / 7.082` | `0 / 6` | `0.875 / 0.875` | `0.969 / 0.688` | `1.000 / 0.875 / 0.625` | `1.000 / 0.000` | `0.031` | `1.00` |

