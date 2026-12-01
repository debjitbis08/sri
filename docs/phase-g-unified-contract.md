# Confirmation Contract — Phase G Scope C: Single Retained `UnifiedPhaseGAgent` Across L1, G1, and G2

**Status:** Executed 2026-12-01 on fresh seeds `726–730` (from clean committed revision `3708c44`, **`git.dirty = false`**) — **`DET_UNIFIED = PASS` (`bit_exact = True`)**, **`U1 = CONFIRMED` (`5/5`, `DynamicViews3Core AUC = 1.000`, `L1 sym/eq = 1.000`)**, **`U2 = CONFIRMED` (`5/5`, `100% ParseSlate` CLUTRR `0.666–0.680` raw / `0.994` graph / `117` Horn rules in retained `core.meta_rules`)**, **`U5 = CONFIRMED` (`5/5`, official untouched `SymbolicAlchemy` `85.2%–88.6%` of exact optimal oracle, `82.6%–92.9%` on unseen `offset=2, bonus=30` rewards)**, and **`U6 = CONFIRMED` (`5/5`, ONE retained `UnifiedPhaseGAgent` instance, exact `0.0000` retention drift across all `7` checks, `3.54–3.55 MB < 5 MiB` single cumulative plastic footprint holding ALL 5 domains simultaneously)** | **`U3 = REJECTED` (`4/5`; `5/5` universal `d=2, pts=9, 1D/3D ok`, `0.904–0.922` clean on `727–730` & `0.912–0.950` noise on `5/5`, with `s726 clean = 0.894` vs `>= 0.900`)** and **`U4 = REJECTED` (`3/5`; `5/5` `permΔ = 0.000`, `parse_full = 0.971–0.993`, `EVOI ask = 1.00/0.00`, `amb = 1.000`, with narrow misses on `s726` `ast=raw=0.829` & single-verb draw and `s730` `Δexp = -2,828`)**.  
**Fresh seeds:** `726, 727, 728, 729, 730` (5 strictly unused seeds, disjoint from dev smoke `520`, Phases A–F `546–705`, Step L1 `706–710`, Step G.1 `711–715`, Step G.2 `716–720`, and Step G.2-v2 `721–725`). Zero hyperparameter, architecture, or threshold changes permitted after running `726–730`.  
**Historical artifacts:** All frozen contracts and reports (`706–725`) remain strictly untouched.

**Scope (Completing Scope C from both Phase G independent audits):**
Runs **ONE single retained `UnifiedPhaseGAgent` instance** sequentially across all Phase G benchmarks without resetting or dropping prior readers/memories, with explicit thin adapter boundaries and **zero idle core**:
1. **`U1` (L1 CHILDES Grounding + Real `DynamicViews3Core` Consolidation):**
   - Populates `UnifiedCoreV0` (`d=64, k=4, h=32, pz=16`) via `ReadingSense v1` `ParseSlate`, saturates `is_a*` via `core.wm_slate` + `core.meta_rules`, runs defeasible overrides in `core.taxonomy` and reversible `eq` diminutives in `core.quotient`, and **genuinely consolidates and queries `core.core` (`DynamicViews3Core`)** for positive vs. negative relational triple AUC (eliminating the idle `DynamicViews3Core` critique).
2. **`U2` (G1a/G1b CLUTRR via `ParseSlateRelationReader` + Retained `core.meta_rules`):**
   - Reads full `CLUTRR` (`9,074` train, `1,146` test) **strictly through `ParseSlate`** (`tokens`, `mentions`, `frames`), eliminating G1's raw spaCy `Doc` bypass.
   - Induces binary Horn composition rules from opaque `k = 2, 3` graphs directly into the **same retained `UnifiedCoreV0.meta_rules`** under disjoint relation IDs (`offset = 6`, preserving L1's `is_a*` rule intact).
3. **`U3` (G1c Rectified StepGame via Shared `ParseSlateRelationReader` + Universal $d$-D `GeneralAxisAlgebraCore`):**
   - Reads rectified `StepGame` (`correct_clean` + `correct_noise`, `k = 1..10`) **strictly through the exact same `ParseSlateRelationReader` class** (zero `len(s)==1 and s.isupper()` hardcoding; entities come from general UD argument/mention projection).
   - Replaces G1c's hardcoded `n_rels == 9` Moore-neighborhood basis vectors with closed-form $O(R^2)$ minimal-absorption-degree $d$-dimensional axis discovery (`GeneralAxisAlgebraCore`), verified simultaneously on `1D (R=3)`, `2D (StepGame R=9)`, and `3D (R=27)` plus `PE.STNLoopClosureSlate` `SE(2)` noisy loop closure.
4. **`U4` (G2a/G2b Rule-Free BabyAI + Honest Egocentric EVOI via Shared `Gate1SkillCompiler` & `core.evoi`):**
   - Unsupervised `GridAffordanceLearner` verified via bijective ID-permutation invariance (`permuted_id_solve_delta <= 0.05`), `ParseSlateActionGrounder` with full `loc_hint` + precedence signature, `STN` vs. `Toposort` vs. `No-Order`, shared `PD.Gate1SkillCompiler` with optimal-length guard (strictly saving A\* expansions!), and strictly egocentric `G2b` EVOI (`16` ambiguous + `16` unambiguous, zero grid peeking, real grounded verbs `go_to`/`pick_up`).
5. **`U5` (G2c Official Untouched `SymbolicAlchemy` via Shared `core.evoi` & Shared `Gate1SkillCompiler`):**
   - Runs DeepMind's exact untouched `dm_alchemy.symbolic_alchemy.SymbolicAlchemy` (`40` eps × `10` trials/seed + `12` unseen `offset=2, bonus=30` alt-reward eps) directly through `agent.core.evoi.evoi` and `agent.skill_compiler` against proven exact optimal joint-allocation oracle, `explore_then_plan`, and official-style `random_bot`.
6. **`U6` (Zero-Forgetting Retention Audit & Single Cumulative `< 5 MB` Plastic Budget):**
   - Re-evaluates the **EXACT SAME retained `UnifiedPhaseGAgent` instance** (without resetting!) on L1 (both symbolic AND `DynamicViews3Core` AUC), CLUTRR (`Graph` + `Raw`), StepGame (`clean` + `noise`), and BabyAI (`28` probe episodes across all 7 levels), requiring exact **`0.000` retention delta** across every prior task.
   - Measures the **single cumulative plastic footprint** retaining ALL tasks simultaneously (`UnifiedCoreV0` + CLUTRR Horn & `ParseSlate` reader + StepGame axis algebra & `ParseSlate` reader + BabyAI grounder & induced mechanics + shared `Gate1SkillCompiler` + `CoreLanguageBridge` + Alchemy causal memory) under **`5,242,880 B` (`5 MiB`)**.
   - Captures `git` status **at process start** before writing reports so **`git.dirty == false`** is genuinely verified in `-runtime.json`.

**Code:** [experiments/phase_g_unified_agent.py](../experiments/phase_g_unified_agent.py), [experiments/phase_g_unified_contract.py](../experiments/phase_g_unified_contract.py), [tests/test_phase_g_unified.py](../tests/test_phase_g_unified.py).

---

## 1. Prior Work & Architectural Boundaries

Full audit history and primary-source citations are recorded in [prior work §Scope C](prior-work.md) and [independent Phase G evidence review](phase-g-independent-review.md):
- **Reusable cognitive architectures:** Soar (Laird 2012 **[read]**) provides longstanding precedent for combining shared memory, learning, symbolic reasoning, and task problem solving across domains.
- **Explicit adapter boundaries (honest disclosure):** One shared `UnifiedCoreV0`, one shared `ReadingSense v1` (`ParseSlate`), one shared `LanguageRealizerV1`, and one shared `PD.Gate1SkillCompiler` operate across all 5 benchmarks; thin domain-interface adapters (`ParseSlateRelationReader` instances for CLUTRR/StepGame, `GeneralAxisAlgebraCore`, `ParseSlateActionGrounder`, `InducedGridMechanics`, and per-episode Alchemy causal tables) are explicitly enumerated and counted inside the single cumulative `< 5 MB` plastic budget.

---

## 2. Frozen Design, Complexity & Separated Resource Accounting

Per [computation reporting](computation-reporting.md):
- **Thread & hardware pinning:** `5` single-thread CPU workers (`torch.set_num_threads(1)`, `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`), bit-exact replay on `seed = 726`.
- **Dev-smoke selection/tuning cost (measured on `seed = 520` before freeze):** `394.15 s` wall (`393.55 s` aggregate CPU including replay; earlier pre-regularization smoke diagnostic `423.51 s` wall / `422.89 s` CPU also logged for full transparency = `817.66 s` cumulative dev-smoke wall).
- **Separated peripheral vs. cumulative retained plastic vs. process memory (measured on dev smoke `seed = 520`):**
  - **Frozen peripheral `spacy-en-sm-syntax` (`MIT`, `clear`, `ner` disabled, `[0, 0]` vectors):** `1,650,300` frozen params, `9,075,464 B` (`9.08 MB`) active disk, `0` stored vectors in core.
  - **Stage 1 `LanguageRealizerV1`:** `0` neural params.
  - **Single cumulative retained plastic state (`< 5,242,880 B` cap, holding ALL 5 tasks simultaneously):**
    - Retained `UnifiedCoreV0` (incl. consolidated `DynamicViews3Core` `1.71 MB` + `117` `meta_rules` + `taxonomy` + `quotient`): `~1.71 MB`;
    - Retained CLUTRR `ParseSlateRelationReader` + Horn aux: `~1.54 MB`;
    - Retained StepGame `ParseSlateRelationReader` + `72 B` `GeneralAxisAlgebraCore`: `~0.13 MB`;
    - Retained BabyAI `ParseSlateActionGrounder` + `InducedGridMechanics` + shared `PD.Gate1SkillCompiler` + `CoreLanguageBridge` + Alchemy peak causal memory: `~0.02 MB`;
    - **Cumulative total plastic bytes (`seed = 520`):** **`3.41 MB` (`65.0%` of 5 MiB cap)**.
  - **Peak worker process RSS:** reported separately in `-runtime.json` (`~1.2–1.6 GiB` dominated by Python/PyTorch/spaCy runtime + batch `ParseSlate` objects during CLUTRR training).
- **Complexity orders:**
  - `UnifiedCoreV0` consolidation: $O(S \cdot |E_{\text{pos}}| \cdot d \cdot k)$ (`45` steps, `~1.3 s`);
  - `ParseSlateRelationReader`: $O(\text{epochs} \cdot N_{\text{ex}} \cdot \bar{f})$ sparse SGD + $O(|V|^2 \log |V|)$ Kruskal MST;
  - `GeneralAxisAlgebraCore`: $O(R^2)$ closed-form minimal-absorption-degree isomorphism (independent of dimension $d$);
  - `RuleFreeGridPlanner` + shared `Gate1SkillCompiler`: $O(E_{\text{exp}} \log E_{\text{exp}})$ A\* with $O(1)$ optimal-guarded macro lookup;
  - `RuleFreeAlchemyAgent` + exact optimal oracle: $O(N_{\text{obs}} d^2 + d^3)$ ridge fit + Pareto simple-path enumeration + branch-and-bound over `3` stones.

---

## 3. Pre-Committed Pass/Fail Bars (`5/5` Fresh Seeds `726–730`)

Global determinism bar **`DET_UNIFIED`: `bit_exact == True`** (repeating `seed = 726` bit-for-bit). Every track is evaluated strictly `5/5` across `726–730`.

| Track | Scope | Pre-Committed Bar (`5/5` fresh seeds `726–730`) |
|---|---|---|
| **`U1`** | L1 CHILDES grounding + real `DynamicViews3Core` consolidation | `l1_symbolic_acc == 1.0`, `l1_eq_diminutive_acc == 1.0`, `l1_views3_core_auc >= 0.95` |
| **`U2`** | G1a/G1b CLUTRR (`ParseSlate` + retained `core.meta_rules`) | `induced_horn_rules >= 100`, `graph_overall_acc >= 0.95`, `graph_unseen_k4_to_10_acc >= 0.95`, `raw_parseslate_overall_acc >= 0.60`, `parseslate_used_directly == True`, `registered_in_retained_core_meta_rules == True` |
| **`U3`** | G1c StepGame (`ParseSlate` + universal $d$-D `GeneralAxisAlgebraCore`) | `dim == 2`, `unique_points == 9`, `fit_accuracy >= 0.99`, `clean_overall_acc >= 0.90`, `noise_overall_acc >= 0.90`, `se2_loop_closure_contracted == True`, `universal_1d_3d_axis_discovery_ok == True`, `parseslate_used_directly == True` |
| **`U4`** | G2a/G2b Rule-free BabyAI + honest egocentric EVOI + shared `Gate1` | `discovered_direct_transforms >= 1`, `discovered_conditional_transforms >= 1`, `permuted_id_solve_delta <= 0.05`, `parse_en_exact_full_rate >= 0.90`, `raw_english_solve_rate >= 0.85`, `raw_vs_ast_gap <= 0.08`, `stn_gain_vs_no_order >= 0.35`, `shared_gate1_babyai_promoted >= 5`, `shared_gate1_babyai_hits >= 10`, `gate1_expansions_saved > 0`, `evoi_ask_rate_on_ambiguous == 1.0`, `evoi_ask_rate_on_unambiguous == 0.0`, `evoi_solved_ambiguous_rate >= 0.90`, `evoi_net_gain_vs_always_ask > 0.0`, `evoi_choice_round_trip_acc == 1.0`, `evoi_choice_corruption_reject_rate == 1.0`, `len(distinct_verbs_asked) >= 2` |
| **`U5`** | G2c Official untouched `SymbolicAlchemy` via shared `core.evoi` & `Gate1` | `agent_vs_exact_oracle_ratio >= 0.78`, `gain_vs_explore_then_plan >= 40.0`, `gain_vs_random_bot >= 60.0`, `alt_reward_agent_vs_oracle_ratio >= 0.70`, `discovered_potions_mean >= 5.0`, `evoi_probe_decisions_mean > 0.0`, `evoi_act_decisions_mean > 0.0`, `shared_gate1_alchemy_promoted_total >= 10` |
| **`U6`** | Zero-forgetting sequential retention & single cumulative `< 5 MB` plastic budget | `single_retained_core_instance == True`, all `7` retention deltas (`l1_sym`, `l1_views3_auc`, `clutrr_graph`, `clutrr_raw`, `stepgame_clean`, `stepgame_noise`, `babyai_probe`) `== 0.0`, `under_5mb_cumulative_budget == True`, `licence_status == "clear"`, `weights_verified == True`, `ner_disabled == True`, `vectors_shape == [0, 0]`, `stored_vectors_in_core == 0`, `realizer_neural_params == 0` |

---

## 4. Results (Executed 2026-12-01, Fresh Seeds `726–730`, Clean Revision `3708c44`)

- **Verdicts:** **`DET_UNIFIED = PASS` (`bit_exact = True`)**, **`U1 = CONFIRMED` (`5/5`)**, **`U2 = CONFIRMED` (`5/5`)**, **`U5 = CONFIRMED` (`5/5`)**, **`U6 = CONFIRMED` (`5/5`)** | **`U3 = REJECTED` (`4/5`)**, **`U4 = REJECTED` (`3/5`)** — all narrow misses preserved honestly without re-running `726–730`.
- **Provenance & hashes:**
  - Git revision: `3708c4434d20a882ae5608bb3feb16437854cbf4`, **`dirty: false`** (verified at process launch).
  - Scientific JSON SHA-256: `f75b97290ea4d4df30bbeb28bed607674ecc2feccc1a48e1f427fb4ef9187cf2`
  - Artifacts: [phase-g-unified-contract.json.gz](../reports/phase-g-unified-contract.json.gz) and [phase-g-unified-contract-runtime.json](../reports/phase-g-unified-contract-runtime.json).
- **Computation:** **`418.71 s` wall** (`5` single-thread CPU workers, **`1,284.67 s` aggregate worker CPU**, `199.74 s` bit-exact replay on `seed = 726`, `max_worker_peak_rss = 1,232.3 MiB`, `peak_cuda_bytes: null` — CPU-only; prior cumulative dev-smoke selection cost on `seed = 520` recorded in `-runtime.json`: `817.66 s` wall / `816.44 s` CPU).
- **Single cumulative retained plastic footprint (`5/5` seeds, ALL 5 domains retained simultaneously under `< 5,242,880 B`):**
  - Frozen peripheral `spacy-en-sm-syntax` (`MIT`, `clear`, `ner` disabled, `[0, 0]` vectors): `1,650,300` frozen params, `9,075,464 B` (`9.08 MB`) active disk, `0` stored vectors in core.
  - Stage 1 `LanguageRealizerV1`: `0` neural params.
  - **Cumulative retained plastic state:** **`3,544,748–3,550,740 B` (`3.54–3.55 MB`, `67.7%` of `5 MiB` cap)** (`UnifiedCoreV0` incl. consolidated `DynamicViews3Core` `1.71 MB` + `117` `meta_rules` + `taxonomy` + `quotient`: `1,711,688 B`; CLUTRR `ParseSlateRelationReader` + Horn aux: `1,678,600 B`; StepGame `ParseSlateRelationReader` + `72 B` `GeneralAxisAlgebraCore`: `132.5–135.5 KB`; BabyAI `ParseSlateActionGrounder` + `InducedGridMechanics`: `18.3–21.5 KB`; shared `PD.Gate1SkillCompiler`: `1.61–1.67 KB`; shared `CoreLanguageBridge`: `672 B`; Alchemy peak causal memory: `1.36–1.46 KB`).

### 4.1 Per-Seed Breakdown (`726–730`)

| Seed | `U1` L1 Sym / Eq / `views3` AUC | `U2` CLUTRR (`ParseSlate` + `meta_rules`) Graph / Raw (`k4–10`) | `U3` StepGame (`ParseSlate` + $d$-D Alg) Clean (`k10`) / Noise (`k10`) · `d`/`pts` | `U4` BabyAI+EVOI Parse / AST·Raw / PermΔ / `Gate1` (`Δexp`) / EVOI Ask·Amb | `U5` Official `SymbolicAlchemy` Agent/Oracle (Ratio) · ETP / Rand · Alt | `U6` Cum. Plastic · Max Ret. Δ | Wall |
|---:|---|---|---|---|---|---|---:|
| `726` | `1.00 / 1.00 / 1.000` | `0.994 / 0.680` (`0.671`) | `0.894` (`0.82`) **MISS** / `0.912` (`0.88`) · `2/9` | `0.979 / 0.829·0.829` **MISS** / `0.000` / `+1,078` / `1.00·0.00` · `1.00` (`go_to` only) | `262.6 / 297.3` (`0.883`) · `162.2 / 155.3` · `0.869` | `3.55 MB` · **`0.0000`** | `218.5 s` |
| `727` | `1.00 / 1.00 / 1.000` | `0.994 / 0.668` (`0.661`) | `0.908` (`0.86`) / `0.916` (`0.84`) · `2/9` | `0.993 / 0.900·0.900` / `0.000` / `+1,109` / `1.00·0.00` · `1.00` (`2` verbs) | `248.0 / 287.9` (`0.861`) · `157.1 / 147.8` · `0.929` | `3.54 MB` · **`0.0000`** | `215.2 s` |
| `728` | `1.00 / 1.00 / 1.000` | `0.994 / 0.669` (`0.662`) | `0.910` (`0.94`) / `0.916` (`0.82`) · `2/9` | `0.986 / 0.921·0.914` / `0.000` / `+1,373` / `1.00·0.00` · `1.00` (`2` verbs) | `249.0 / 292.1` (`0.852`) · `171.4 / 153.1` · `0.908` | `3.55 MB` · **`0.0000`** | `216.9 s` |
| `729` | `1.00 / 1.00 / 1.000` | `0.994 / 0.666` (`0.659`) | `0.904` (`0.80`) / `0.950` (`0.90`) · `2/9` | `0.971 / 0.936·0.921` / `0.000` / `+910` / `1.00·0.00` · `1.00` (`2` verbs) | `249.6 / 288.1` (`0.866`) · `145.8 / 140.3` · `0.857` | `3.55 MB` · **`0.0000`** | `218.5 s` |
| `730` | `1.00 / 1.00 / 1.000` | `0.994 / 0.673` (`0.665`) | `0.922` (`0.92`) / `0.936` (`0.90`) · `2/9` | `0.986 / 0.921·0.914` / `0.000` / `-2,828` **MISS** / `1.00·0.00` · `1.00` (`2` verbs) | `249.0 / 281.0` (`0.886`) · `165.0 / 145.3` · `0.826` | `3.55 MB` · **`0.0000`** | `217.2 s` |

### 4.2 Honest Diagnosis & What Scope C Establishes

1. **Single retained agent & zero catastrophic forgetting confirmed (`5/5` on `U1`, `U2`, `U5`, `U6`):**
   - One persistent `UnifiedPhaseGAgent` instance sequentially executed L1 (`CHILDES`), G1 (`CLUTRR` + `StepGame`), and G2 (`BabyAI` + official untouched `SymbolicAlchemy`) without resetting, maintaining **exact `0.0000` retention drift across all 7 re-evaluation checks (`5/5`)** inside **`3.54–3.55 MB < 5 MiB`** cumulatively.
   - `UnifiedCoreV0.core` (`DynamicViews3Core`) was genuinely consolidated and queried (`AUC = 1.000`, `5/5`), eliminating the idle-core critique.
   - Routing CLUTRR **100% through `ParseSlate`** (zero raw spaCy bypass) actually **improved** raw-text CLUTRR accuracy to **`0.666–0.680`** (`0.659–0.671` on unseen `k = 4..10`, vs. `0.655–0.666` in historical G1b) while registering all `117` induced Horn rules inside the retained `core.meta_rules` alongside L1's `is_a*` rule.
   - Official untouched `SymbolicAlchemy` running directly through the agent's shared `core.evoi` and shared `Gate1SkillCompiler` achieved **`85.2%–88.6%`** of the proven exact optimal joint-allocation oracle (`+78–104` over `explore_then_plan`, `+96–109` over `random_bot`, **`82.6%–92.9%`** on unseen `offset=2, bonus=30` rewards).
2. **Exact root causes of the narrow `U3` (`4/5`) and `U4` (`3/5`) misses (preserved honestly without re-running `726–730`):**
   - **`U3` `s726` (`clean_overall_acc = 0.894`, `447/500` vs. `>= 0.900`, while `noise = 0.912` passed):** Replacing G1c's hardcoded single-uppercase-letter StepGame extractor and hardcoded 9-rel Moore basis with the unified `ParseSlateRelationReader` + universal closed-form $d$-D `GeneralAxisAlgebraCore` (`dim = 2, pts = 9, 1D/3D ok` on `5/5`) introduces a realistic ~`1%` per-hop `ParseSlate` reading error that compounds over `k = 1..10` hops (`~0.99^5 ≈ 0.95`, `~0.99^10 ≈ 0.90`), placing `s726` 3 stories below `0.900`.
   - **`U4` `s726` (`ast = raw = 0.829 < 0.85`, `gap = 0.000`, and `verbs = ['go_to']`) & `s730` (`Δexp = -2,828`):** On `s726`, the randomly drawn multi-room `SynthSeq` episodes were harder even for the `AST` upper bound (`0.829`, exact `0.000` reading gap), and all 16 random ambiguous `G2b` episodes happened to draw `GoToLocal` rooms (`go_to` only, because `GoToLocal` rooms had higher same-color multi-object density than `PickupLoc`). On `s730`, 4/5 seeds saved `+910` to `+1,373` A\* expansions (`+1,642` aggregate), while one multi-room episode on `s730` still saw an approach-side frontier shift from a compiled macro (`-2,828`).
3. **Next unused confirmation seed:** **`731`** (ready for **Step G.3 — `ARC-AGI-1` & `ARC-AGI-2`**, strictly pre-committing to general non-hardcoded primitives without domain-specific DSLs).
