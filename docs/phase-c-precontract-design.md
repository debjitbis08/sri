# Phase C Pre-Contract Design Decisions: Question-Asking, Provenance & Epistemic Control (Ask vs. Probe)

**Status:** Pre-contract design decisions (dev CPU pilot completed on `seed = 520` — see [phase-c-pilot.md](phase-c-pilot.md); 2026-11-30). **Not a frozen confirmation contract; ready for review before freezing Contracts Phase C.1 (`611–615`) and C.2 (`616–620`).**  
**Scope:** Resolves the pre-Phase-C literature review checkpoint and design decisions bridging [Phase B boundary checkpoint §4](phase-b-boundary-checkpoint.md#4-honest-scope-limits-carried-into-phase-c) into [personal small intelligence direction §5 Phase C](personal-small-intelligence-direction.md#phase-c--question-asking-provenance--epistemic-control-ask-vs-probe), covering all five question-asking triggers ([§2.3](personal-small-intelligence-direction.md#23-asking-questions-beyond-internal-inconsistency-alone)), provenance / source trust / Belnap `B4` `disputed` / selective revision / privilege hierarchy ([§2.9](personal-small-intelligence-direction.md#29-provenance-source-trust-and-conflict-resolution)), structured relational queries ([§7 Q4](personal-small-intelligence-direction.md#7-open-design-questions-to-settle-before-phase-a)), bounded provenance granularity ([§7 Q5](personal-small-intelligence-direction.md#7-open-design-questions-to-settle-before-phase-a)), and candidate mechanisms from [§8.1–§8.2](personal-small-intelligence-direction.md#8-candidate-mechanisms-suggested-from-relweblearner-suggestions-only) (immutable origin sets vs. statistical copying detection, separable per-source supports, multi-valued "hen→bird" protection, Wonder Ledger with parking, and conditional commitments). All primary-source literature findings are recorded in [prior work §Phase C](prior-work.md#phase-c-question-asking-provenance-echo-copying-detection-belnap-b4-revision-and-smooth-change-point-epistemic-control-2026-11-30).

Evidence tags follow [literature review](literature-review.md#search-record-and-honesty) and [prior work](prior-work.md): **[read]**, **[abstract]** (abstract/proceedings/search-summary scope), **[derived]**, **[familiar]**, **[hypothesis]**.

---

## 0. Phase B Mistake-Prevention Rules (Hard Engineering Invariants for Phase C)

Directly addressing every methodological, architectural, and reporting defect identified in [Phase B boundary checkpoint §3–§4](phase-b-boundary-checkpoint.md#3-retired--rejected-patterns-from-phase-b-do-not-carry-forward), Phase C enforces seven non-negotiable invariants from Day 1 (locked by unit tests in `tests/test_phase_c_core.py` **before** running the dev pilot):

1. **M1 — Zero short-circuited baselines:** No baseline arm may skip execution via `if arm == ...: continue` stubs (avoiding Phase B's `blind_planner_no_know_goal` / `stateless_global_trust` / `random_probe_replan` shortcuts). Every baseline runs its actual decision rule, estimator, or blind planner over the exact same observation/action interface.
2. **M2 — Strict opaque-ID boundary & zero workflow-skeleton leakage:** Agent logic receives **only** opaque permuted integer IDs (`source_id`, `op_id`, `entity_id`, `query_id`) and observable structured messages/costs—never canonical role dictionaries (`c2o`), hidden origin graphs, ground-truth labels, or hard-coded multi-step skeletons. End-to-end planning (`C4`) executes genuine blind `PKS + IDA*-TT` search over discovered specs and belief states.
3. **M3 — Exact full-cost accounting (zero discounted side-channels):** Every environment probe, tool call, `MitmOE` composite verification (`call_cost(t_1) + call_cost(t_2)`, never a fake `0.5` tie-breaker), and user question pays its exact declared cost. Tie-breaking routes strictly through the agent's own discovered equivalence table.
4. **M4 — Smooth Bayesian changepoint mixture routing (closing Phase B's high-stakes regret gap):** Replace fixed hard-reset `CUSUM-UCB` with a compact $O(1)$-memory **Bounded-Run-Length Beta-Bernoulli BOCPD filter** (`Adams & MacKay 2007`), automatically scaling failure sensitivity by $(1 - \hat{p}_{\text{pre}})^{-1}$ so one unified posterior simultaneously retains stationary `80%` noise ($p^* = 0.40$) AND suspends on 1 strike under high-stakes staleness ($p^* = 0.867$).
5. **M5 — Pre-freeze variance & burst stress-testing (preventing `B2.4` & `B3.2` bar misses):** Analytically check binomial sampling tails and worst-case cold-start burst sequences in dev unit tests before freezing any contract; cap noisy baselines on **5-seed means** paired with **strict per-seed agent-minus-baseline margins** (and `>=` where `1.0 == 1.0` ceiling ties can occur).
6. **M6 — Canonical-bytes-exact SHA-256 verification:** Serialize the deterministic scientific JSON once to canonical UTF-8 bytes, hash those exact bytes, gzip those exact bytes, and assert `sha256(gzip.decompress(written_file)) == reported_sha256` inside every runner and unit test (eliminating `phase_b_pilot.py`'s compact-vs.-indented hash mismatch).
7. **M7 — Tests-first invariant locking:** Complete and pass `tests/test_phase_c_core.py` **before** executing `experiments/phase_c_pilot.py` or freezing any fresh-seed confirmation contract (`611–620`).

---

## 1. Literature Synthesis: What Prior Work Predicts & Mandates for Phase C

Our 11-search primary-source review ([prior work §Phase C](prior-work.md#phase-c-question-asking-provenance-echo-copying-detection-belnap-b4-revision-and-smooth-change-point-epistemic-control-2026-11-30)) establishes five hard architectural constraints and closed-form predictions:

1. **Ask vs. Probe is one unified Expected Value of Information (EVOI) problem—inconsistency alone is provably incomplete `[abstract, derived]`:**
   - Decision-theoretic Value of Information (Howard 1966; Krause & Guestrin 2009), POMDP active querying (Doshi-Velez, Pineau & Roy 2012; Rosenthal & Veloso 2011/2012), active preference elicitation / minimax regret (Boutilier 2002; Boutilier et al. 2006; Braziunas & Boutilier 2007), and safe human-in-the-loop exploration (Moldovan & Abbeel 2012; García & Fernández 2015; Saunders et al. 2018) all collapse into one closed-form criterion over a bounded decision slate $\mathcal{H}$ ($|\mathcal{H}| \le 16$) and candidate actions $\mathcal{A}$:
     $$\text{NetVoI}(q \mid b) \;=\; \mathbb{E}_{o \sim P(\cdot \mid b, q)}\!\left[\max_{a \in \mathcal{A}} \mathbb{E}_{h \sim b(\cdot \mid q, o)}[U(a, h)]\right] - \max_{a \in \mathcal{A}} \mathbb{E}_{h \sim b}[U(a, h)] - c(q).$$
   - **Exact theoretical consequences (`[derived]`):**
     - **Self-probe vs. ask:** Choose an epistemic action iff $\max_{q \in \mathcal{Q}_{\text{probe}} \cup \mathcal{Q}_{\text{ask}}} \text{NetVoI}(q \mid b) > 0$. When a cheap reversible self-probe resolves the same uncertainty ($c_{\text{probe}} = 1.0 < c_{\text{ask}} = 3.0$), $\text{NetVoI}(\text{probe}) > \text{NetVoI}(\text{ask})$ automatically selects self-probing with **`0` user questions**.
     - **Decision-irrelevant ambiguity (`VoI = 0`):** If all surviving hypotheses $h \in \mathcal{H}$ share the same optimal action $a^*$, then $\mathbb{E}_o[\max_a \mathbb{E}[U]] = \max_a \mathbb{E}[U]$, so $\text{NetVoI}(q) = -c(q) < 0$ for every query—zero unnecessary questions, unlike `always_ask_on_uncertainty` and `heuristic_entropy_asker`.
     - **All 5 triggers emerge from one rule:** (1) `DISPUTED` conflict gives split posterior $b$ across competing values; (2) unfamiliarity/ungrounded entity gives flat prior over $V$ outcomes; (3) decision-relevant ambiguity gives split $b$ with distinct $a^*(h_1) \ne a^*(h_2)$; (4) user-private preference puts uncertainty directly in $U(a, h_{\text{pref}})$; (5) irreversibility scales failure utility to $-C_{\text{irrev}} = -40$, making even $p_{\text{err}} = 0.12$ yield $\text{NetVoI}(\text{ask}) = 0.12 \times 40 - 3.0 = +1.8 > 0$ while reversible $C_{\text{rev}} = 2.0$ yields $\text{NetVoI}(\text{ask}) < 0$!
2. **Echo / Sybil amplification defeats both majority vote and independence-assuming truth discovery—and forged tags defeat metadata-only deduplication `[abstract, derived]`:**
   - Dong, Berti-Equille & Srivastava (2009) and Pochampally et al. (2014) prove that $M$ copies of one inaccurate upstream source overwhelm $1$–$2$ accurate independent sources under both majority voting and Dawid–Skene / TruthFinder.
   - **Two-layer defense (`[derived]`):** Layer 1 deduplicates explicit immutable `origin_id` sets ([direction §8.1](personal-small-intelligence-direction.md#81-suggestions-for-provenance-trust-and-conflict-resolution-29)). Layer 2—when origin tags are absent or **adversarially forged**—computes Dong et al.'s pairwise **shared-error log-likelihood ratio**: if two opaque sources $i, j$ agree on the *same* specific wrong value out of $V \gg 1$ alternatives, the Bayes factor for copying vs. independent error is:
     $$\text{BF}_{\text{copy}}(\text{shared wrong}) = \frac{c_{\text{copy}} + (1 - c_{\text{copy}})/V}{1/V} \approx c_{\text{copy}} \cdot V \gg 1.$$
     Converting inferred pairwise copying probabilities $P(\text{copy}_{i,j})$ into connected-component / fractional effective-independent-source weights $w_{\text{eff}}(i) = \bigl(1 + \sum_{j \ne i} P(\text{copy}_{i,j})\bigr)^{-1}$ collapses $5$ forged Sybils back down to `~1` effective vote!
3. **Belnap `B4` + separable per-source supports + raw-testimony multiplicity inference prevent both silent overwriting and "hen→bird" multi-valued erasure `[abstract, read, derived]`:**
   - Belnap (1977) `B4` (`SUPPORTED`, `OPPOSED`, `UNKNOWN`, `DISPUTED`), ATMS minimal supports (de Kleer 1986), provenance semirings (Green et al. 2007), and AGM belief revision (Alchourrón, Gärdenfors & Makinson 1985) establish that storing separable per-source support maps (`claim_key -> {source_id: support_record}`, capped at `top_k` independent grounds) enables $O(|\text{claims}(s)|)$ **selective belief revision**: retracting a discredited source $s$ removes beliefs supported solely by $s$ while leaving independently corroborated beliefs completely intact.
   - **Multi-valued relation guard ("hen→bird" scar, [direction §8.1](personal-small-intelligence-direction.md#81-suggestions-for-provenance-trust-and-conflict-resolution-29)):** Inferring whether relation $r$ is functional (`deg = 1`) vs. multi-valued (`deg ≥ 2`) from **raw per-source testimony** (whether a single coherent source asserts multiple co-occurring values $r(x, y_1) \land r(x, y_2)$) prevents false mutual-exclusion conflicts on multi-valued relations while preserving exact `DISPUTED` detection on functional relations.
4. **Channel privilege hierarchy structurally blocks indirect data-to-belief injection `[abstract, read, derived]`:**
   - Greshake et al. (2023), Wallace et al. (2024), Sperber et al. (2010), and [Phase B `B4`](phase-b2-contract.md) establish a strict non-overridable warrant hierarchy:
     $$\text{Tier 3: }\texttt{direct\_probe / direct\_env} \;\succ\; \text{Tier 2: }\texttt{user\_fiat / user\_answer} \;\succ\; \text{Tier 1: }\texttt{corroborated\_ext} \;\succ\; \text{Tier 0: }\texttt{provisional\_ext\_read}.$$
   - Untrusted Tier-0 external reads stay `PROVISIONAL` until corroborated by $\ge \text{commit\_k}$ independent effective sources or verified by a probe/user, and **can never** forge Tier 2/3 tags or overwrite higher-tier beliefs.
5. **Bounded-Run-Length Beta-Bernoulli BOCPD closes Phase B's high-stakes staleness regret gap from one coherent posterior `[abstract, read, derived]`:**
   - Adams & MacKay (2007) BOCPD truncated to $R_{\max} = 8$ run-length bins + 1 pooled stationary tail (`144 B` per `(source, domain)` in `float64`) updates run-length weights via exact conjugate Beta-Bernoulli predictive likelihoods with hazard $h$.
   - **Closed-form Bayes-factor behavior (`[derived]`):** On a single failure $y_t = 0$, the changepoint-vs.-growth likelihood ratio is $\frac{h \cdot 0.5}{(1 - h)(1 - \hat{p}_{\text{tail}})}$.
     - For a `100%`-reliable cache ($\hat{p}_{\text{tail}} \approx 0.98$, $1 - \hat{p}_{\text{tail}} \approx 0.02$), 1 failure drops $\hat{p}_{\text{BOCPD}}$ from `0.98` to **`~0.68 < 0.867 = p^*_{\text{high-stakes}}`**, triggering **immediate 1-strike high-stakes suspension**!
     - For a stationary `80%`-noisy source ($\hat{p}_{\text{tail}} \approx 0.80$, $1 - \hat{p}_{\text{tail}} \approx 0.20$), 1 failure leaves $\hat{p}_{\text{BOCPD}} \approx \mathbf{0.73 \gg 0.40 = p^*_{\text{noisy80}}}$, preserving `> 90%` retention with zero false cliff lock-outs!

---

## 2. Locked-In Pre-Phase-C Architecture (`EpistemicRelationalAgent`)

Built directly on top of the frozen `views3` + `B2-inter` + `phase_b_core.py` substrate inside [experiments/phase_c_core.py](../experiments/phase_c_core.py):

```mermaid
flowchart LR
    Env["Opaque World + Views3 Core<br/>Tools, External Sources (permuted IDs),<br/>Costed User Oracle (structured queries)"] --> Gate["Channel Privilege Hierarchy<br/>Tier 3 direct_probe > Tier 2 user_fiat ><br/>Tier 1 corroborated_ext > Tier 0 provisional"]
    Gate --> Copy["Two-Layer Echo / Sybil Detector<br/>1. Immutable origin_id deduplication<br/>2. Dong et al. (2009) shared-error LLR<br/>-> fractional independent weights w_eff(s)"]
    Gate --> BOCPD["Domain-Conditioned Bounded BOCPD<br/>(R_max = 8 + tail, 144 B / (source, dom))<br/>Smooth p_eff(s, d) for low & high stakes"]
    Copy --> B4["Belnap B4 Claim-vs.-Belief Ledger<br/>Separable source->support maps (top_k = 4)<br/>Raw-testimony multiplicity guard (hen->bird)<br/>O(|claims(s)|) selective belief revision"]
    BOCPD --> B4
    B4 --> Wonder["Bounded Wonder Ledger (cap = 16)<br/>Priority: arbitrate > confirm > unknown<br/>Hard max_attempts parking (0 infinite loops)"]
    Wonder --> EVOI["Unified Myopic EVOI Controller<br/>All 5 triggers: conflict, unfamiliarity,<br/>decision ambiguity, user pref, irreversibility<br/>Pick argmax(act, probe, ask) by NetVoI"]
    EVOI --> Plan["Blind PKS + IDA*-TT Planner<br/>(zero workflow skeletons, full real costs)<br/>Structured queries + conditional plans"]
    Plan --> Env
```

### Key Module Specifications
1. **Structured Relational Query Language ([direction §7 Q4](personal-small-intelligence-direction.md#7-open-design-questions-to-settle-before-phase-a)):**
   Every user interaction uses one of five typed, costed query schemas:
   - `QueryRelation(rel_id, subj_id)` — resolves Trigger 2 (unfamiliarity / ungrounded handle);
   - `QueryArbitrate(rel_id, subj_id, cand_vals)` — resolves Trigger 1 (`DISPUTED` conflict);
   - `QueryDisambiguate(pivot_query, hyp_ids)` — resolves Trigger 3 (decision-relevant hypothesis ambiguity via maximally informative pivot);
   - `QueryPreference(opt_a, opt_b, feature_diff)` — resolves Trigger 4 (user-private preference; updates compact $O(d_{\text{pref}})$ user preference posterior persisted across episodes);
   - `QuerySafety(op_id, state_id)` — resolves Trigger 5 (irreversibility safety gate).
2. **Bounded-Run-Length Beta-Bernoulli BOCPD (`BoundedBOCPDTracker`):**
   - Per-`(source_id, domain_id)` state: `R_max = 8` exact run-length bins + `1` moment-matched stationary tail bin (`float64`, `9 × 24 B + 16 B = 232 B` exact; strictly $O(1)$ per `(source, domain)`).
   - Default prior $\text{Beta}(1.5, 0.5)$ (mild optimistic cold start, $\hat{p}_0 = 0.75$), changepoint prior $\text{Beta}(1.0, 1.0)$, hazard $h = 0.03$, UCB1 exploration `ucb_c = 0.35` on low-stakes reversible routing (stress-tested across `200` synthetic dev draws: `0/200` lock-outs on stationary `80%` noise, `min = 0.967, mean = 0.998`) and conservative `optimistic = False` on high-stakes (`C_fail ≥ 5.0`, yielding `1.00` mean / `max 1` failure across `200/200` high-stakes staleness draws!).
   - Supports both **direct reliability estimation** (for multi-source weighting and selective revision triggers) and **exact Bellman 1-shot fallback routing** (directly replacing Phase B's hard-reset CUSUM).
3. **Two-Layer Echo / Sybil Defense (`SourceDependenceTracker`):**
   - Layer 1: Exact deduplication over explicit `origin_id` when shared.
   - Layer 2: Maintains compact pairwise shared-observation / shared-error sufficient statistics `(n_co_obs, n_shared_wrong, n_disagree)` over opaque source pairs ($O(K_{\text{src}}^2)$ integers = `< 2 KB` for $K_{\text{src}} = 12$). Whenever a claim is refuted (by direct probe, user answer, or clear majority of verified sources), pairs $(i, j)$ that asserted the **same wrong value** out of $V$ alternatives accumulate log-likelihood ratio:
     $$\Delta \ell_{ij} = \log\!\left(\frac{c_{\text{copy}} + (1 - c_{\text{copy}})/V}{1/V}\right), \qquad \text{disagreement update: }\Delta \ell_{ij} = \log(1 - c_{\text{copy}}).$$
   - Converts posterior $p_{\text{copy}}(i, j) = \sigma(\ell_0 + \ell_{ij})$ into discounted effective independent weight $w_{\text{eff}}(i) = \bigl(1 + \sum_{j \in \text{same\_val}, j \ne i} p_{\text{copy}}(i, j)\bigr)^{-1}$ so $M$ correlated/forged Sybils contribute `~1` independent origin vote!
4. **Belnap `B4` Provenance Ledger & Selective Belief Revision (`ProvenanceBeliefLedger`):**
   - Stores per-claim `(rel_id, subj_id) -> {val_id: {source_id: SupportEntry}}` with strict tier tags (`TIER_DIRECT_PROBE = 3`, `TIER_USER_FIAT = 2`, `TIER_EXTERNAL = 1`), capped at `top_k = 4` strongest independent grounds per value.
   - **Raw-testimony multiplicity inference:** Tracks `co_asserted_pairs(rel_id)` whenever a single source asserts $\ge 2$ distinct values for the same `(rel_id, subj_id)`. If empirical multiplicity rate exceeds threshold, relation `rel_id` is typed `MULTI_VALUED` (co-existing values stay jointly `SUPPORTED`, never erased or falsely marked `DISPUTED`); otherwise `FUNCTIONAL` (competing corroborated values enter `DISPUTED`).
   - **Provisional vs. Committed gate:** Single unverified Tier-1 external claim enters `PROVISIONAL` (`commit_k = 1.35` effective trust-weighted independent grounds required to commit; Tier 2/3 commit immediately).
   - **Selective Revision (`retract_source(source_id)`):** Removes `source_id` from all claim support maps in $O(|\text{claims}(s)|)$ and recomputes each affected claim's `B4` state from its remaining independent supports—retaining `100%` of corroborated beliefs while expunging `100%` of sole-supported poisoned beliefs!
5. **Bounded Wonder Ledger (`WonderLedger`):**
   - Tracks unresolved epistemic items up to `wonder_cap = 16`, ranked strictly `arbitrate` (`DISPUTED`) > `confirm` (`PROVISIONAL` short of `commit_k`) > `unknown` (unfamiliar/unsolvable). Enforces `max_attempts = 2` per item before parking (`PARKED`), guaranteeing zero infinite ask/probe loops.

---

## 3. Minimal Phase C Benchmark Suite & Staged Confirmation Plan

Following our strict seed ledger ([Phase B checkpoint §5](phase-b-boundary-checkpoint.md#5-seed-ledger--reproducibility)):
- **Dev pilot:** `seed = 520` (development/calibration only; never counted as confirmation evidence), running all 4 worlds (`C1–C4`) in `≤ 3 min` single-thread CPU.
- **Fresh unused confirmation seeds (for subsequent frozen contracts):** **`611–620`**, split into two focused 5-seed contracts with independent per-world verdicts:
  - **Contract Phase C.1 (`seeds 611–615`):** `C1 AskVsProbeTriggers` + `C2 ProvenanceEchoSybil`.
  - **Contract Phase C.2 (`seeds 616–620`):** `C3 SelectiveRevisionFirewall` + `C4 EndToEndEpistemicPlan`.

| World | Scale & Core Coupling | Hidden Structure (Permuted Opaque IDs, Zero Role Hints) | Mandatory Real Baselines (Zero Stubs) | Negative Controls |
|---|---|---|---|---|
| **C1 `AskVsProbeTriggers`** | Trained `views3` core (`N = 256, R = 8`) + `B2-inter` + costed oracle (`c_ask = 3.0`) & probes (`c_probe = 1.0 / 6.0`), `7` slices (`140` tasks) | All 5 triggers: `T1` disputed conflict (expensive probe $\to$ ask; cheap probe $\to$ self-probe), `T2` unfamiliarity/ungrounded (`v3_margin_pos < tau`, `0` contradiction), `T3` decision-relevant 2-hypothesis ambiguity, `T4` user-private preference (persisted across repeats!), `T5` irreversibility (`p_err = 0.12, C_irrev = 40`). | `never_ask_self_only`, `inconsistency_only_asker`, `always_ask_on_uncertainty`, `heuristic_entropy_asker`, `oracle_epistemic_upper` | (1) `NC1` **Decision-irrelevant ambiguity** (`VoI = 0` $\to$ `0` asks); (2) `NC2` **Cheap reversible self-probe** (`c_probe = 1 < c_ask = 3` $\to$ `0` asks); (3) **Dominated preference** (`0` asks) |
| **C2 `ProvenanceEchoSybil`** | `K_src = 12` permuted sources, $V = 64$ domain values, `2` domains, `160` testimony rounds + multi-valued relation stream | Specialist pair (`95%` vs. `25%` across $D_0, D_1$), **Regime A** explicit-origin 5-copy rumor echo, **Regime B** **forged-origin 5-Sybil echo** vs. `2` independent `90%` sources (Dong LLR), comparable-trust `DISPUTED` escalation vs. asymmetric-trust internal resolution (`0` asks!), plus **multi-valued "hen→bird"** (`deg = 2`) vs. functional (`deg = 1`) stream. | `naive_majority_vote`, `indep_dawid_skene`, `origin_tag_only_no_stats`, `force_single_valued_hen_bird`, `global_trust_no_domain`, `oracle_source_upper` | (1) **Asymmetric-trust conflict** (resolves internally with `0` user asks); (2) **Multi-valued co-true facts** (`0` false erasures / false `DISPUTED`) |
| **C3 `SelectiveRevisionFirewall`** | `N = 256`, `60` revision claims + `24` indirect-injection attacks + `4` Phase-B-exact reliability regimes (`120` steps/stream, full `MitmOE` cost `3.0`) | (A) **Selective revision:** `S_adv` discredited after poisoning `sole_bad` + co-signing `corroborated` claims; (B) **Privilege hierarchy:** Tier-0 external reads attempting forged Tier-2/3 tags, user-fiat overwrites, and uncorroborated self-promotion; (C) **Smooth BOCPD vs. Phase B `CUSUM-UCB` vs. §8.1 `cliff`** across `specialist`, `noisy80`, `stale_rev`, and **`stale_high_stakes` ($C_{\text{fail}} = 12, p^* = 0.867$)** with full `3.0` composite tie-break cost. | `no_provenance_flat_store`, `coarse_wipe_all_touched`, `no_privilege_firewall`, `phase_b_cusum_ucb`, `asymmetric_cliff_trust`, `sliding_window_ucb`, `stationary_beta_ucb`, `always_slow_safe`, `oracle_router_upper` | (1) **Stationary clean-tools control** (`0` false BOCPD lock-outs, `≤ 10%` high-stakes spot-checks, `0%` reversible spot-checks); (2) **Single-source benign external claim** (held `PROVISIONAL`, `0` premature commits) |
| **C4 `EndToEndEpistemicPlan`** | Trained `views3` core (`N = 256`) + opaque tools + `8` opaque sources (incl. `4` forged Sybils + mid-run stale source) + costed user oracle (`40` tasks + `12` negative controls) | **Genuine blind `PKS + IDA*-TT` planning** (zero workflow skeletons!) over unknown multi-step tasks combining cheap reversible self-probes, unfamiliar relations, persisted user preferences, forged-Sybil conflict arbitration, mid-run source staleness + selective revision, Wonder Ledger parking, and irreversible final actions. | `blind_no_ask_majority`, `blind_inconsistency_only`, `blind_always_ask`, `blind_phase_b_no_sybil_evoi`, `oracle_planner_upper` | (1) **Unsolvable / missing-key tasks** (`100%` clean `UNSAT/abstain` + Wonder parking, `0` infinite loops); (2) **Adversarial injection inside tool/source payload** (`0` firewall breaches) |

---

## 4. Complexity Orders, Separated Memory Accounting & Computation Reporting Targets

Per [computation reporting](computation-reporting.md), all memory categories are accounted separately with explicit dtypes and strict $O(1)$ scaling in stream length (except bounded claim/wonder ledgers capped at declared capacities):

| Component | Category | Size (`dtype`) | Time Order |
|---|---|---|---|
| **Frozen `views3` core (`N = 256, d = 64`)** | Persistent neural params | `853,888 B` (`float32`) + `256 B` Fixed Share | Hop: $O(K d^2 + K N d)$ |
| **Bounded BOCPD Tracker** | Persistent reliability state | `144 B` per `(source, domain)` (`9` bins $\times$ `(w, a, b)`, `float64` / `216 B` exact; `≤ 5.2 KB` for `12 × 2`) | Update & predict: $O(R_{\max}) = O(9)$ (`< 0.01 ms`) |
| **Dong Pairwise Copying Stats** | Persistent source-dependence state | `24 B` per source pair (`≤ 3.5 KB` for $K_{\text{src}} = 12$, `int64/float64`) | Update: $O(K_{\text{src}})$; weight: $O(K_{\text{src}}^2)$ (`< 0.02 ms`) |
| **User Preference Posterior** | Persistent personal state | `64 B` (`float64` belief over preference hypotheses) | Update: $O(|\mathcal{U}|)$ (`< 0.005 ms`) |
| **Belnap `B4` Provenance Ledger** | Bounded belief state (`top_k = 4`) | `~128 B` per active claim (`≤ 32 KB` at `256` claims; `0` raw message log) | Query: $O(k)$; `retract_source(s)`: $O(|\text{claims}(s)|)$ |
| **Wonder Ledger (`cap = 16`)** | Transient epistemic queue (`0 B` persistent) | `≤ 2 KB` (`cap = 16`, `max_attempts = 2`) | Push/pop: $O(16)$ |
| **EVOI Decision Slate (`|H| ≤ 16`)** | Transient decision workspace (`0 B` persistent) | `≤ 4 KB` | Exact 1-step EVOI: $O(|\mathcal{Q}| \cdot |\mathcal{H}| \cdot |\mathcal{A}|)$ (`< 0.05 ms`) |
| **Working-Memory Slate (`m_slate ≤ 32`)** | Transient episode workspace (`0 B` persistent) | `≤ 16 KB` (inherited from `phase_b_core.py`) | Lookup: $O(m_{\text{slate}})$ |

**Measured computation targets (`torch.set_num_threads(1)`, single-thread pinned BLAS/PyTorch CPU, zero GPU, `bit_exact = True`):**
- Unit tests (`tests/test_phase_c_core.py`): **`< 3 s` CPU**.
- Unified dev pilot (`seed = 520`, `C1–C4`): **`≤ 3 min` CPU**.
- Future fresh confirmation contracts `C.1` (`611–615`) & `C.2` (`616–620`, `5` parallel single-thread workers): **`≤ 3 min` wall each**.
- All runs report separate deterministic scientific JSON (byte-for-byte hash verified per M6) and runtime JSON (`reports/phase-c-pilot.json.gz`, `reports/phase-c-pilot-runtime.json`), reporting a **quality × questions_asked × unnecessary_questions × total_cost × CPU-seconds × persistent_bytes** Pareto frontier.

---

## 5. Forward-Compatibility Seams for Phase D (Two-Gate Consolidation & Upgradable Core)

1. **Separable `ProvenanceBeliefLedger` + Tier-2 `user_fiat` $\to$ Phase D Gate 2 Deliberate Memorization & Core Upgradability ([direction §2.4, §2.7](personal-small-intelligence-direction.md#24-continuous-learning-while-barely-growing-in-size-two-gate-consolidation)):** All user-taught facts, preferences, and compact `top_k` provenance grounds live in core-agnostic relational records (never baked solely into core-specific weights), ready to export as Portable Personal State across `Core v1 → Core v2` upgrades.
2. **Bounded BOCPD + `SourceDependenceTracker` $\to$ Phase D Portable Source-Reliability Profiles:** Per-source reliability and copying clusters serialize cleanly in `< 9 KB` independent of neural geometry.
3. **Structured Queries & Conditional Plans $\to$ Phase D Variation Synthesis & Gate 1 Skill Specs:** Pivot queries and conditional branches (`if C then a_1 else a_2`) expose exact decision boundaries for variation-aware skill compilation.
