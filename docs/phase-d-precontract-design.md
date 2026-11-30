# Phase D Pre-Contract Design Decisions: Two-Gate Consolidation, Variation-Aware Skill Compilation, Bounded Personal Growth & Upgradable Core Portability

**Status:** Pre-contract design decisions (completed 2026-11-30; dev CPU pilot [phase-d-pilot.md](phase-d-pilot.md), fresh confirmation contracts [phase-d1-contract.md](phase-d1-contract.md) & [phase-d2-contract.md](phase-d2-contract.md), follow-up [phase-d-followup-contract.md](phase-d-followup-contract.md), and [Phase D boundary checkpoint](phase-d-boundary-checkpoint.md) closed).  
**Scope:** Resolves the pre-Phase-D literature review checkpoint and architectural decisions bridging [Phase C boundary checkpoint](phase-c-boundary-checkpoint.md) into [personal small intelligence direction §5 Phase D](personal-small-intelligence-direction.md#phase-d--two-gate-consolidation--bounded-personal-growth), covering Two-Gate Consolidation ([§2.4](personal-small-intelligence-direction.md#24-continuous-learning-while-barely-growing-in-size-two-gate-consolidation)), habit suspension ([§2.5](personal-small-intelligence-direction.md#25-suspending-learned-behavior-to-try-a-new-perspective-breaking-local-consistency)), practice as learning the generative pattern of valid variations ([§2.6](personal-small-intelligence-direction.md#26-practice-as-learning-the-generative-pattern-of-valid-variations)), upgradable intelligence core portability (`Core v1 → Core v2`, [§2.7](personal-small-intelligence-direction.md#27-upgradable-intelligence-core-without-losing-personal-knowledge)), open design questions [§7 Q2, Q3, Q5](personal-small-intelligence-direction.md#7-open-design-questions-to-settle-before-phase-a), and `cf`-tagged counterfactual simulation + belief-set diff auditing ([§8.2](personal-small-intelligence-direction.md#82-suggestions-for-curiosity-ambiguity-simulation-and-upgrades-23-2527)). All primary-source literature findings are recorded in [prior work §Phase D](prior-work.md#phase-d-two-gate-consolidation-variation-aware-skill-compilation-bounded-personal-growth--upgradable-core-portability-2026-11-30).

**Epistemic Scope Tag ([direction §5.1](personal-small-intelligence-direction.md#51-epistemic-scope--sequencing-decision-ae-synthetic-mechanistic-specs--phase-f-real-child-world)):** Phase D is a **controlled synthetic mechanistic unit specification** isolating consolidation, Minton anti-blowup, generative variation synthesis, bounded personal growth, and cross-core portability on discrete relational worlds (`views3` + `B2-inter` + `phase_b/c_core.py`). Real-world developmental grounding follows after `Phase D → Phase E` in `Phase F`.

Evidence tags follow [literature review](literature-review.md#search-record-and-honesty) and [prior work](prior-work.md): **[read]**, **[abstract]**, **[derived]**, **[familiar]**, **[hypothesis]**.

---

## 0. Hard Engineering Invariants for Phase D (`M1–M8`)

Carrying forward Phase C's `M1–M7` and adding three Phase D-specific invariants locked by unit tests in `tests/test_phase_d_core.py` **before** running the dev pilot:

1. **M1 — Zero short-circuited baselines:** Every baseline arm in `D1–D4` executes its real algorithm (real `IDA*-TT` planner, real macro branching, real SGD weight finetuning, real sliding FIFO cache, real cold-start `Core v2` discovery, real raw-trace replay) over the identical observation/action interface.
2. **M2 — Strict opaque-ID boundary & zero workflow-skeleton leakage:** Agent logic receives only opaque permuted integer IDs (`op_id`, `rel_id`, `source_id`, `entity_id`) and observable responses—never canonical operator names, hidden rewrite graphs, or ground-truth type labels.
3. **M3 — Exact cost, expansion & byte accounting:** Every `IDA*-TT` node expansion, macro check, `views3` verifier pass, counterfactual simulation, and persistent byte category (`base_core`, `gate1_specs`, `gate1_cache`, `gate2_facts`, `trust_profiles`, `pref_posterior`, `transient_buf`) is measured and reported separately per [computation reporting](computation-reporting.md).
4. **M4 — Canonical-bytes-exact SHA-256 verification:** Every runner serializes deterministic scientific JSON once via `PC.save_scientific_report`, hashes those exact UTF-8 bytes, gzips them, and asserts `PC.verify_scientific_report` on readback, keeping nondeterministic timing in a separate `-runtime.json`.
5. **M5 — Counterfactual provenance isolation (`committed_has_no_cf`, §8.2):** All internal simulations during variation synthesis (`D2`) and habit-suspension auditing (`D4`) run inside a `CounterfactualSandbox` stamping simulated traces `"cf"` and are structurally prevented from mutating committed Gate 2 beliefs (`assert audit_committed_has_no_cf(ledger)`).
6. **M6 — Genuine architectural incompatibility in `Core v1 → Core v2` (`D4`):** `Core v1` (`OnlineViews3Core`, `d = 48, k = 3, h = 12`, independent seed) and `Core v2` (`OnlineViews3Core`, `d = 64, k = 4, h = 16`, distinct seed) have strictly incompatible tensor shapes (`48 != 64`), guaranteeing `PortablePersonalState` carries **zero neural tensors** and proves real cross-architecture upgrade portability.
7. **M7 — Explicit stream-scaling proof for bounded growth (`D3`):** `D3` measures persistent bytes across transient stream lengths $T \in \{1\times, 2\times, 4\times\}$ with fixed personal facts/skills/sources, verifying flat $O(\text{skills} + \text{facts} + \text{sources})$ growth vs. $\Theta(T)$ unbounded experience logs.
8. **M8 — Tests-first invariant locking:** Complete and pass `tests/test_phase_d_core.py` **before** running `experiments/phase_d_pilot.py` or freezing fresh-seed confirmation contracts `D.1` (`626–630`) and `D.2` (`631–635`).

---

## 1. Literature Synthesis: What Prior Work Predicts & Mandates for Phase D

Our primary-source review ([prior work §Phase D](prior-work.md#phase-d-two-gate-consolidation-variation-aware-skill-compilation-bounded-personal-growth--upgradable-core-portability-2026-11-30)) establishes four structural requirements:

1. **Minton's utility problem (Minton 1988/1990; Botea et al. 2005; Ellis et al. 2021; Bowers et al. 2023) `[abstract, read, derived]`:**
   - Unfiltered macro addition reduces depth $L$ on matching tasks while inflating branching $b \mapsto b + |\mathcal{M}|$ on *all* tasks (already reproduced as a `5.47×` search blowup in [Track 1b](memory-interface-v6-track1b-contract.md) **[read]**).
   - **Design mandate:** Gate 1 compiles a candidate chain $\pi_0$ **only if** (i) $|\pi_0| \ge 2$ (no useless 1-step macros), (ii) it recurs $\ge k_{\text{rec}}$ times across distinct start states (rejecting one-off noise), (iii) empirical net savings $\text{NetUtil} = \text{saved\_expansions} - \lambda_{\text{branch}} \cdot \text{overhead\_checks} > 0$, (iv) skills are indexed by their invariant relational goal signature `target_sig` so unrelated tasks suffer zero branching blowup, and (v) the skill bank is hard-capped (`max_skills = 16`) with online utility eviction.
2. **Variability of practice + version-space boundaries + E-graph rewrite compactness (Schmidt 1975; Mitchell 1982; Willsey et al. 2021) `[abstract, derived]`:**
   - Repeating one fixed trajectory $\pi_0$ yields brittle habits; accepting unverified substitutions yields spurious equivalence; caching explicit fallback paths per obstacle set $B$ scales $O(|\text{variants}|)$ and fails on unseen compositional multi-blocks $B_1 \land B_2$.
   - **Design mandate:** Store each Gate 1 skill as a compact core-agnostic declarative tuple **`(C, G, boundary_positives, boundary_negatives)`** ($O(|C| + |\mathcal{G}|)$ bytes), where local rewrite generators $\mathcal{G}$ (commutativity, operator equivalence, 2-step algebraic identities) are admitted **only after passing cross-type near-boundary negative probes** and are composed on demand via bounded rewrite search + `"cf"`-tagged internal `views3` verification (`C ∧ ¬B`).
3. **CLS separation & provenance-gated explicit relational memory vs. weight-only continual learning (Kumaran et al. 2016; Kirkpatrick et al. 2017; Parisi et al. 2019; Hu et al. 2022; Meng et al. 2023) `[abstract, read, derived]`:**
   - Weight-only updates suffer interference across long streams, cannot selectively retract a single discredited source, and couple personal facts to one model's weight geometry; raw replay logs grow $\Theta(T)$.
   - **Design mandate:** Separate **transient session working memory** (flushed between sessions $\implies 0\text{ B}$ persistent noise) from a **bounded core-agnostic Gate 2 Relational Store** built on Phase C's `ProvenanceBeliefLedger` + Tier `3 > 2 > 1 > 0` privilege firewall + `BoundedBOCPDTracker` + `SourceDependenceTracker`. Persistent personal growth stays strictly $O(|\text{skills}| + |\text{Gate 2 facts}| + |\text{sources}|)$.
4. **Knowledge compilation separation & belief-set diff auditing (Darwiche & Marquis 2002; [direction §2.7, §8.2](personal-small-intelligence-direction.md#27-upgradable-intelligence-core-without-losing-personal-knowledge)) `[abstract, derived]`:**
   - Separating the **core-agnostic declarative source (`PortablePersonalState`, zero neural tensors)** from the **core-specific compiled cache (`CoreCompiledSkillCache`, rebuildable $d \times d$ fast-path matrices & verifier thresholds)** lets an incompatible upgrade (`Core v1 (d = 48, K = 3) → Core v2 (d = 64, K = 4)`) preserve `100%` of Gate 2 knowledge & trust calibration immediately (verified by `BeliefSetDiff`), recompile native Gate 1 fast paths at a small fraction of cold-start cost, and shed `Core v1` workaround quirks via non-destructive **habit suspension auditing** (§2.5).

---

## 2. Locked-In Pre-Phase-D Architecture (`TwoGatePersonalAgent`)

Implemented inside [experiments/phase_d_core.py](../experiments/phase_d_core.py) directly on top of frozen `views3` (`PA.OnlineViews3Core`), `PB.ThreeValuedMask`, and `PC` (`BoundedBOCPDTracker`, `SourceDependenceTracker`, `ProvenanceBeliefLedger`, `UserPreferencePosterior`):

```mermaid
flowchart LR
    Stream["Multi-Session Personal Stream<br/>(recurring tasks, one-off noise,<br/>user teachings, ext reads, retractions)"] --> WM["Transient Session Working Memory<br/>(flushed between sessions: 0 B persistent)"]
    Stream --> FW["Channel Privilege Firewall<br/>Tier 3 probe > Tier 2 user_fiat ><br/>Tier 1 corroborated > Tier 0 provisional"]
    WM --> G1["Gate 1: Utility-Gated Skill Compiler<br/>recurrence >= 3, len >= 2, NetUtil > 0<br/>Goal-indexed + max_skills = 16 cap"]
    G1 --> Spec["DeclarativeSkillSpec (C, G, boundary)<br/>O(|C| + |G|) bytes, ZERO tensors<br/>+ cf-tagged CounterfactualSandbox"]
    FW --> G2["Gate 2: ProvenanceBeliefLedger<br/>+ BOCPD & Dong Sybil Profiles<br/>+ UserPreferencePosterior"]
    Spec --> PPS["PortablePersonalState (Core-Agnostic Source)<br/>Canonical JSON, 0 neural weights"]
    G2 --> PPS
    PPS -->|"Mount & Recompile<br/>+ Habit Suspension Audit<br/>+ BeliefSetDiff"| V2["Upgraded Core v2 (d=64, K=4)<br/>Native Rebuildable Fast Cache<br/>(0% Gate 2 loss, sheds v1 quirks)"]
```

### Resolving Open Design Questions [§7 Q2, Q3, Q5](personal-small-intelligence-direction.md#7-open-design-questions-to-settle-before-phase-a)
- **Q2 (Gate 1 compiled skill representation):** Every promoted skill stores (a) a portable core-agnostic `DeclarativeSkillSpec` (`target_signature`, `canonical_chain`, verified `RewriteRule` generators $\mathcal{G}$, `≤ 6` positive & `≤ 6` near-boundary negative examples; `~350–650 B` each) AND (b) an ephemeral core-specific `CoreCompiledSkillCache` (composite `views3` `lin_0` matrix $M_{\text{skill}} \in \mathbb{R}^{d \times d}$ + calibrated `v3_margin_pos` verifier threshold, rebuilt natively on core upgrade).
- **Q3 (Gate 2 deliberate memory representation):** Core-agnostic bounded relational slot bank (`ProvenanceBeliefLedger`, `gate2_cap = 256`, `top_k = 4` independent grounds per value) indexed in $O(1)$ by `(rel_id, subj_id)` with strict Tier `3 > 2 > 1 > 0` write protection and zero weight-overwrite drift.
- **Q5 (Provenance granularity):** `top_k = 4` strongest independent grounds per claim value plus reverse index `source_id -> claims` enables exact $O(|\text{claims}(s)|)$ selective revision at `~128 B`/claim (`≤ 32 KB` at capacity) with `0` raw replay log.

---

## 3. Minimal Phase D Benchmark Suite & Staged Confirmation Plan

Following our strict seed ledger ([Phase C checkpoint §5](phase-c-boundary-checkpoint.md#5-seed-ledger--reproducibility)):
- **Dev pilot:** `seed = 520` (development/calibration only; never counted as confirmation evidence), running all 4 worlds (`D1–D4`) in `≤ 3 min` single-thread CPU.
- **Fresh unused confirmation seeds (for frozen contracts):** **`626–635`**, split into two focused 5-seed contracts with independent per-world verdicts:
  - **Contract Phase D.1 (`seeds 626–630`):** `D1 Gate1SkillCompilation` + `D2 VariationSkillSynthesis`.
  - **Contract Phase D.2 (`seeds 631–635`):** `D3 Gate2BoundedPersonalGrowth` + `D4 CoreUpgradePortability`.

| World | Scale & Core Coupling | Hidden Structure (Opaque Permuted IDs) | Mandatory Real Baselines (Zero Stubs) | Negative Controls |
|---|---|---|---|---|
| **D1 `Gate1SkillCompilation`** | Frozen `views3` (`N = 256, d = 64`) + `IDA*-TT` over `10` opaque ops (`6` sessions, `180` train + `70` eval episodes) | `3` recurring depth-`3..4` skill families (unseen eval starts), `1` frequent trivial 1-step family, `40` one-off depth-`3` noise tasks, `40` held-out unrelated depth-`3` transfer tasks | `no_compilation_base_planner`, `naive_compile_all_macros`, `frequency_only_no_utility_gate`, `unbounded_episodic_cache`, `oracle_skill_upper` | (1) **One-off noise stream** (`0` promotions, `0` byte growth); (2) **Unrelated transfer tasks** (`≤ 1.02×` base expansions — zero Minton blowup vs. `naive_compile_all_macros`) |
| **D2 `VariationSkillSynthesis`** | Frozen `views3` (`N = 256, d = 64`) + `ThreeValuedMask` clusters + `11` opaque ops (`4` skills, `60` boundary calibration pairs, `48` single & unseen compositional multi-block obstacle trials) | Global commuting & 2-step algebraic equivalences (`op_AB == op_A ∘ op_B`, aliases) mixed with **type-conditional traps** (`op_trap1`, `op_trap2` agreeing on half of entities and failing on the other half!) and **non-commuting decoy** (`rol1`); `cf`-tagged sandbox verification | `repetition_only_rigid_macro`, `naive_unverified_substitution`, `lookup_table_variant_cache`, `oracle_variation_upper` | (1) **Subtle near-boundary invalid variations** (`op_trap1`/`op_trap2` wrong-type & non-commuting swaps rejected); (2) **Counterfactual isolation** (`committed_has_no_cf == True`, `0` unsafe external actions) |
| **D3 `Gate2BoundedPersonalGrowth`** | Frozen `views3` (`N = 256, d = 64`) + `8` sessions + explicit $1\times / 2\times / 4\times$ transient scaling sweep + `User A` vs. `User B` divergence | `24` explicit Tier-2 `user_fiat` facts + user preference across `8` sessions, `16` corroborated Tier-1 + `16` `S_adv`-poisoned claims, `24` indirect Tier-0 injection attempts, Session-6 `S_adv` retraction, `80 → 160 → 320` transient noise stream | `weight_finetune_no_gate2`, `unprotected_sliding_cache`, `no_provenance_flat_store`, `coarse_wipe_all_touched`, `unbounded_raw_experience_log` | (1) **Untrusted injection attempts** (`0/24` breaches); (2) **4× transient scaling** (`byte_ratio_4x_1x <= 1.05` vs. `~4.0×` raw log); (3) **Two-user divergence** (`< 5%` byte delta over frozen core) |
| **D4 `CoreUpgradePortability`** | **Two incompatible neural cores:** `Core v1` (`d = 48, K = 3, h = 12`, independent seed) $\to$ `Core v2` (`d = 64, K = 4, h = 16`, fresh seed) | `Core v1` runs `4` personal sessions (Gate 2 facts, prefs, BOCPD + Dong Sybil trust, `3` Gate 1 specs including `1` `Core v1` suboptimal 3-step workaround quirk), exports tensor-free `PortablePersonalState`, mounts on `Core v2` with native recompilation, habit-suspension quirk audit & `BeliefSetDiff` | `cold_start_core_v2_no_transfer`, `frozen_core_v1_no_upgrade`, `blind_trace_replay_transfer`, `weight_only_no_portable_gate2` | (1) **Zero-tensor portability proof** (`48 != 64` strict shape mismatch); (2) **Zero Gate 2 / trust / pref loss** (`BeliefSetDiff`: `0` lost, `0.0` trust delta); (3) **Quirk shedding** (strictly beats `Core v1` & `blind_trace_replay`) |

---

## 4. Complexity Orders, Separated Memory Accounting & Computation Reporting Targets

Per [computation reporting](computation-reporting.md):

| Component | Category | Size (`dtype`) | Time Order |
|---|---|---|---|
| **Frozen `Core v2` (`views3`, `N=256, d=64, K=4`)** | Persistent neural base | `854,144 B` (`float32` + Fixed Share) | Hop: $O(K d^2 + K N d)$ |
| **Frozen `Core v1` (`views3`, `N=256, d=48, K=3`)** | Persistent neural base (upgrade source) | `423,424 B` (`float32` + Fixed Share) | Hop: $O(K d^2 + K N d)$ |
| **Gate 1 `DeclarativeSkillSpec` bank (`cap = 16`)** | Portable personal state (zero tensors) | `~400–650 B`/skill (`≤ 10.4 KB` at cap) | Goal-indexed lookup: $O(1)$; rewrite search: $O(|\mathcal{G}|^d)$ bounded |
| **Gate 1 `CoreCompiledSkillCache`** | Rebuildable core-specific cache | `16,384 B`/skill (`d=64`, `float32`); `9,216 B` (`d=48`) | Direct fast-path eval: $O(d^2 + N d)$ |
| **Gate 2 `ProvenanceBeliefLedger` (`cap = 256`)** | Portable personal state (`top_k = 4`) | `~128 B`/claim (`≤ 32 KB` at cap) | Query: $O(k)$; `retract_source(s)`: $O(|\text{claims}(s)|)$ |
| **Trust + Sybil + Preference Profiles** | Portable personal state (`float64`/`int64`) | `≤ 6 KB` (`232 B`/pair BOCPD + `24 B`/pair Dong + `32 B` pref) | Update: $O(R_{\max} + K_{\text{src}})$ |
| **Transient Session Buffer & `cf` Sandbox** | Transient workspace (`0 B` persistent) | `≤ 16 KB` (cleared at session end) | Per-episode $O(1)$ |

**Measured computation targets (`torch.set_num_threads(1)`, single-thread pinned CPU, zero GPU, `bit_exact = True`):**
- Unit tests (`tests/test_phase_d_core.py`): **`< 3 s` CPU**.
- Unified dev pilot (`seed = 520`, `D1–D4`): **`≤ 2 min` CPU**.
- Fresh confirmation contracts `D.1` (`626–630`) & `D.2` (`631–635`, `5` parallel single-thread workers): **`≤ 2 min` wall each**.
